//! NV40 / PS3 RSX Vertex Program (VP) 128-bit VLIW interpreter.
//!
//! Executes real PS3 compiled Cg/NV40 vertex shader microcode uploaded via
//! `NV4097_SET_TRANSFORM_PROGRAM` (`0x0B80..0x0BFC`) with constant registers
//! `c[0..468]` (`0x1EFC`/`0x1F00..0x1F7C`).

pub const VP_MAX_INSNS: usize = 512;
pub const VP_MAX_CONSTS: usize = 468;

pub struct VpOutput {
    pub pos: [f32; 4],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub uv2: [f32; 2],
    pub tex1: [f32; 4],
}

pub(crate) const SRC_ZERO: u8 = 0;
pub(crate) const SRC_TEMP: u8 = 1;
pub(crate) const SRC_INPUT: u8 = 2;
pub(crate) const SRC_CONST_DIRECT: u8 = 3;
pub(crate) const SRC_CONST_INDEXED: u8 = 4;

pub(crate) const SRC_FLAG_ABS: u8 = 1;
pub(crate) const SRC_FLAG_NEG: u8 = 2;
pub(crate) const SRC_FLAG_ID_SWZ: u8 = 4;

pub(crate) const INSN_FLAG_SAT: u8 = 1;
pub(crate) const INSN_FLAG_COND_TEST: u8 = 2;
pub(crate) const INSN_FLAG_COND_UPDATE: u8 = 4;
const INSN_FLAG_FAST_VEC: u8 = 8;

#[derive(Clone, Copy)]
pub(crate) struct DecodedSrc {
    pub(crate) kind: u8,
    pub(crate) flags: u8,
    pub(crate) idx: u16,
    pub(crate) swz: [u8; 4],
}

impl DecodedSrc {
    #[inline]
    fn decode(src17: u32, abs_flag: bool, input_src: usize, base_const: usize, index_const: bool) -> Self {
        let reg_type = (src17 & 3) as u8;
        let (kind, idx) = match reg_type {
            1 => (SRC_TEMP, (((src17 >> 2) & 0x3F) & 31) as u16),
            2 => (SRC_INPUT, (input_src & 15) as u16),
            3 => {
                if index_const {
                    (SRC_CONST_INDEXED, base_const as u16)
                } else {
                    (SRC_CONST_DIRECT, base_const as u16)
                }
            }
            _ => (SRC_ZERO, 0),
        };
        let sx = ((src17 >> 14) & 3) as u8;
        let sy = ((src17 >> 12) & 3) as u8;
        let sz = ((src17 >> 10) & 3) as u8;
        let sw = ((src17 >> 8) & 3) as u8;
        let neg = ((src17 >> 16) & 1) != 0;
        let mut flags = 0u8;
        if abs_flag {
            flags |= SRC_FLAG_ABS;
        }
        if neg {
            flags |= SRC_FLAG_NEG;
        }
        if sx == 0 && sy == 1 && sz == 2 && sw == 3 {
            flags |= SRC_FLAG_ID_SWZ;
        }
        Self {
            kind,
            flags,
            idx,
            swz: [sx, sy, sz, sw],
        }
    }

    #[inline(always)]
    fn fetch(
        &self,
        addr_val: i32,
        regs: &[[f32; 4]; 32],
        inputs: &[[f32; 4]; 16],
        consts: &[[f32; 4]; VP_MAX_CONSTS],
    ) -> [f32; 4] {
        let raw = match self.kind {
            SRC_TEMP => regs[self.idx as usize],
            SRC_INPUT => inputs[self.idx as usize],
            SRC_CONST_DIRECT => {
                let ci = self.idx as usize;
                if ci < VP_MAX_CONSTS { consts[ci] } else { [0.0; 4] }
            }
            SRC_CONST_INDEXED => {
                let ci = (self.idx as i32).wrapping_add(addr_val).max(0) as usize;
                if ci < VP_MAX_CONSTS { consts[ci] } else { [0.0; 4] }
            }
            _ => [0.0; 4],
        };
        if self.flags == SRC_FLAG_ID_SWZ {
            return raw;
        }
        let mut out = if (self.flags & SRC_FLAG_ID_SWZ) != 0 {
            raw
        } else {
            [
                raw[self.swz[0] as usize],
                raw[self.swz[1] as usize],
                raw[self.swz[2] as usize],
                raw[self.swz[3] as usize],
            ]
        };
        if (self.flags & SRC_FLAG_ABS) != 0 {
            out = [out[0].abs(), out[1].abs(), out[2].abs(), out[3].abs()];
        }
        if (self.flags & SRC_FLAG_NEG) != 0 {
            out = [-out[0], -out[1], -out[2], -out[3]];
        }
        out
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DecodedVpInsn {
    pub(crate) vec_op: u8,
    pub(crate) sca_op: u8,
    pub(crate) addr_swz: u8,
    pub(crate) flags: u8,
    pub(crate) dst_out: u8,
    pub(crate) vec_tmp: u8,
    pub(crate) sca_tmp: u8,
    pub(crate) vec_mask: u8,
    pub(crate) sca_mask: u8,
    pub(crate) cond_op: u8,
    pub(crate) cond_swz: u8,
    pub(crate) s0: DecodedSrc,
    pub(crate) s1: DecodedSrc,
    pub(crate) s2: DecodedSrc,
}

/// Pre-decoded NV40 Vertex Program starting at a specific `start_pc`, with optional
/// native x86-64 SSE2 JIT and Vulkan SPIR-V compilation.
#[derive(Clone)]
pub struct DecodedVp {
    insns: Vec<DecodedVpInsn>,
    max_reg_plus1: usize,
    prog_hash: u64,
    max_const_plus1: usize,
    inputs_mask: u16,
    jit: Option<crate::vp_jit::VpJitFn>,
    spirv: Option<std::sync::Arc<Vec<u32>>>,
}

impl DecodedVp {
    #[inline]
    pub fn prog_hash(&self) -> u64 {
        self.prog_hash
    }

    #[inline]
    pub fn max_const_plus1(&self) -> usize {
        self.max_const_plus1
    }

    #[inline]
    pub fn inputs_mask(&self) -> u16 {
        self.inputs_mask
    }

    #[inline]
    pub fn spirv(&self) -> Option<&std::sync::Arc<Vec<u32>>> {
        self.spirv.as_ref()
    }

    pub fn decode(program: &[[u32; 4]; VP_MAX_INSNS], start_pc: usize) -> Self {
        let mut insns = Vec::with_capacity(32);
        let mut max_reg_plus1 = 0usize;
        let mut max_const_plus1 = 0usize;
        let mut inputs_mask: u16 = (1 << 0) | (1 << 3) | (1 << 8);
        let mut pc = start_pc % VP_MAX_INSNS;
        let mut prog_hash = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..256 {
            let [d0, d1, d2, d3] = program[pc];
            for w in [d0, d1, d2, d3] {
                prog_hash ^= u64::from(w);
                prog_hash = prog_hash.wrapping_mul(0x0100_0000_01b3);
            }
            let vec_op = ((d1 >> 22) & 0x1F) as u8;
            let sca_op = ((d1 >> 27) & 0x1F) as u8;
            let input_src = ((d1 >> 8) & 0xF) as usize;
            let base_const = ((d1 >> 12) & 0x3FF) as usize;

            let index_const = (d3 & 2) != 0;
            let addr_swz = (d0 & 3) as u8;
            let cond_swz = ((d0 >> 2) & 0xFF) as u8;
            let cond_op = ((d0 >> 10) & 7) as u8;
            let cond_test = ((d0 >> 13) & 1) != 0;
            let cond_update = ((d0 >> 14) & 1) != 0;
            let sat = ((d0 >> 29) & 1) != 0;

            let src0 = ((d1 & 0xFF) << 9) | ((d2 >> 23) & 0x1FF);
            let src1 = (d2 >> 6) & 0x1FFFF;
            let src2 = ((d2 & 0x3F) << 11) | ((d3 >> 21) & 0x7FF);
            let abs0 = ((d0 >> 21) & 1) != 0;
            let abs1 = ((d0 >> 22) & 1) != 0;
            let abs2 = ((d0 >> 23) & 1) != 0;

            let s0 = DecodedSrc::decode(src0, abs0, input_src, base_const, index_const);
            let s1 = DecodedSrc::decode(src1, abs1, input_src, base_const, index_const);
            let s2 = DecodedSrc::decode(src2, abs2, input_src, base_const, index_const);

            let dst_out_raw = ((d3 >> 2) & 0x1F) as u8;
            let vec_tmp_raw = ((d0 >> 15) & 0x3F) as u8;
            let sca_tmp_raw = ((d3 >> 7) & 0x3F) as u8;
            let vec_mask = ((d3 >> 13) & 0xF) as u8;
            let sca_mask = ((d3 >> 17) & 0xF) as u8;

            let dst_out = if dst_out_raw < 16 { dst_out_raw } else { 0xFF };
            let vec_tmp = if vec_tmp_raw < 32 { vec_tmp_raw } else { 0xFF };
            let sca_tmp = if sca_tmp_raw < 32 { sca_tmp_raw } else { 0xFF };

            for s in [s0, s1, s2] {
                match s.kind {
                    SRC_TEMP => {
                        max_reg_plus1 = max_reg_plus1.max(s.idx as usize + 1);
                    }
                    SRC_INPUT => {
                        inputs_mask |= 1u16 << (s.idx & 15);
                    }
                    SRC_CONST_DIRECT => {
                        max_const_plus1 = max_const_plus1.max((s.idx as usize + 1).min(VP_MAX_CONSTS));
                    }
                    SRC_CONST_INDEXED => {
                        max_const_plus1 = VP_MAX_CONSTS;
                    }
                    _ => {}
                }
            }
            if vec_tmp < 32 {
                max_reg_plus1 = max_reg_plus1.max(vec_tmp as usize + 1);
            }
            if sca_tmp < 32 {
                max_reg_plus1 = max_reg_plus1.max(sca_tmp as usize + 1);
            }

            let mut flags = 0u8;
            if sat {
                flags |= INSN_FLAG_SAT;
            }
            if cond_test {
                flags |= INSN_FLAG_COND_TEST;
            }
            if cond_update {
                flags |= INSN_FLAG_COND_UPDATE;
            }
            if !sat && !cond_test && !cond_update && vec_mask == 0xF {
                flags |= INSN_FLAG_FAST_VEC;
            }

            insns.push(DecodedVpInsn {
                vec_op,
                sca_op,
                addr_swz,
                flags,
                dst_out,
                vec_tmp,
                sca_tmp,
                vec_mask,
                sca_mask,
                cond_op,
                cond_swz,
                s0,
                s1,
                s2,
            });

            if (d3 & 1) != 0 {
                break;
            }
            pc = (pc + 1) % VP_MAX_INSNS;
        }
        let jit = if std::env::var_os("CELLFORGE_NO_VP_JIT").is_some() {
            None
        } else {
            crate::vp_jit::try_compile_vp(prog_hash, &insns)
        };
        let spirv = crate::vp_spirv::get_or_compile_vp_spirv(
            prog_hash,
            &insns,
            max_reg_plus1.min(32),
            inputs_mask,
        );
        Self {
            insns,
            max_reg_plus1: max_reg_plus1.min(32),
            prog_hash,
            max_const_plus1: max_const_plus1.min(VP_MAX_CONSTS),
            inputs_mask,
            jit,
            spirv,
        }
    }

    #[inline]
    pub fn execute(
        &self,
        inputs: &[[f32; 4]; 16],
        consts: &[[f32; 4]; VP_MAX_CONSTS],
    ) -> VpOutput {
        if let Some(jit_fn) = self.jit {
            let mut regs = std::mem::MaybeUninit::<[[f32; 4]; 32]>::uninit();
            let regs_ptr = regs.as_mut_ptr().cast::<[f32; 4]>();
            let mut outputs = std::mem::MaybeUninit::<[[f32; 4]; 16]>::uninit();
            let out_ptr = outputs.as_mut_ptr().cast::<[f32; 4]>();
            unsafe {
                for i in 0..self.max_reg_plus1 {
                    regs_ptr.add(i).write([0.0; 4]);
                }
                out_ptr.add(0).write(inputs[0]);
                out_ptr.add(1).write(inputs[3]);
                out_ptr.add(7).write(inputs[8]);
                out_ptr.add(8).write([0.0; 4]);
                jit_fn(inputs.as_ptr(), consts.as_ptr(), out_ptr, regs_ptr);
                let o0 = out_ptr.add(0).read();
                let o1 = out_ptr.add(1).read();
                let o7 = out_ptr.add(7).read();
                let o8 = out_ptr.add(8).read();
                return VpOutput {
                    pos: o0,
                    color: o1,
                    uv: [o7[0], o7[1]],
                    uv2: [o7[2], o7[3]],
                    tex1: o8,
                };
            }
        }
        let mut regs = [[0.0f32; 4]; 32];
        let _ = self.max_reg_plus1;
        let mut outputs = [[0.0f32; 4]; 16];
        outputs[0] = inputs[0];
        outputs[1] = inputs[3];
        outputs[7] = inputs[8];
        let mut addr_reg = [0i32; 4];
        let mut cc = [0i8; 4];

        for insn in &self.insns {
            let addr_val = addr_reg[insn.addr_swz as usize];
            let vec_op = insn.vec_op;
            let sca_op = insn.sca_op;

            let s0 = if vec_op != 0 {
                insn.s0.fetch(addr_val, &regs, inputs, consts)
            } else {
                [0.0; 4]
            };
            let s1 = if matches!(vec_op, 2 | 4..=12) {
                insn.s1.fetch(addr_val, &regs, inputs, consts)
            } else {
                [0.0; 4]
            };
            let s2 = if sca_op != 0 || matches!(vec_op, 3 | 4) {
                insn.s2.fetch(addr_val, &regs, inputs, consts)
            } else {
                [0.0; 4]
            };

            let vec_res: Option<[f32; 4]> = match vec_op {
                0 => None,
                1 => Some(s0),
                2 => Some([s0[0] * s1[0], s0[1] * s1[1], s0[2] * s1[2], s0[3] * s1[3]]),
                3 => Some([s0[0] + s2[0], s0[1] + s2[1], s0[2] + s2[2], s0[3] + s2[3]]),
                4 => Some([
                    s0[0].mul_add(s1[0], s2[0]),
                    s0[1].mul_add(s1[1], s2[1]),
                    s0[2].mul_add(s1[2], s2[2]),
                    s0[3].mul_add(s1[3], s2[3]),
                ]),
                5 => {
                    let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2];
                    Some([d; 4])
                }
                6 => {
                    let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2] + s1[3];
                    Some([d; 4])
                }
                7 => {
                    let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2] + s0[3] * s1[3];
                    Some([d; 4])
                }
                8 => Some([1.0, s0[1] * s1[1], s0[2], s1[3]]),
                9 => Some([
                    s0[0].min(s1[0]),
                    s0[1].min(s1[1]),
                    s0[2].min(s1[2]),
                    s0[3].min(s1[3]),
                ]),
                10 => Some([
                    s0[0].max(s1[0]),
                    s0[1].max(s1[1]),
                    s0[2].max(s1[2]),
                    s0[3].max(s1[3]),
                ]),
                11 => Some([
                    if s0[0] < s1[0] { 1.0 } else { 0.0 },
                    if s0[1] < s1[1] { 1.0 } else { 0.0 },
                    if s0[2] < s1[2] { 1.0 } else { 0.0 },
                    if s0[3] < s1[3] { 1.0 } else { 0.0 },
                ]),
                12 => Some([
                    if s0[0] >= s1[0] { 1.0 } else { 0.0 },
                    if s0[1] >= s1[1] { 1.0 } else { 0.0 },
                    if s0[2] >= s1[2] { 1.0 } else { 0.0 },
                    if s0[3] >= s1[3] { 1.0 } else { 0.0 },
                ]),
                13 => {
                    let mask = insn.vec_mask;
                    if (mask & 8) != 0 {
                        addr_reg[0] = s0[0].floor() as i32;
                    }
                    if (mask & 4) != 0 {
                        addr_reg[1] = s0[1].floor() as i32;
                    }
                    if (mask & 2) != 0 {
                        addr_reg[2] = s0[2].floor() as i32;
                    }
                    if (mask & 1) != 0 {
                        addr_reg[3] = s0[3].floor() as i32;
                    }
                    None
                }
                14 => Some([
                    s0[0].fract(),
                    s0[1].fract(),
                    s0[2].fract(),
                    s0[3].fract(),
                ]),
                15 => Some([
                    s0[0].floor(),
                    s0[1].floor(),
                    s0[2].floor(),
                    s0[3].floor(),
                ]),
                _ => None,
            };

            let sca_res: Option<[f32; 4]> = if sca_op == 0 {
                None
            } else {
                let sx = s2[0];
                match sca_op {
                    1 => Some([sx; 4]),
                    2 => Some([if sx != 0.0 { 1.0 / sx } else { 0.0 }; 4]),
                    3 => Some([(if sx != 0.0 { 1.0 / sx } else { 0.0 }).clamp(5.421e-20, 1.884e19); 4]),
                    4 => Some([if sx > 0.0 { 1.0 / sx.sqrt() } else { 0.0 }; 4]),
                    5 => Some([sx.exp2(); 4]),
                    6 => Some([if sx > 0.0 { sx.log2() } else { -128.0 }; 4]),
                    7 => {
                        let x = s2[0].max(0.0);
                        let y = s2[1].max(0.0);
                        let w = s2[3].clamp(-128.0, 128.0);
                        let spec = if x > 0.0 { y.powf(w) } else { 0.0 };
                        Some([1.0, x, spec, 1.0])
                    }
                    13 => Some([if sx > 0.0 { sx.log2() } else { -128.0 }; 4]),
                    14 => Some([sx.exp2(); 4]),
                    15 => Some([sx.sin(); 4]),
                    16 => Some([sx.cos(); 4]),
                    _ => None,
                }
            };

            if let Some(mut v) = vec_res {
                if (insn.flags & INSN_FLAG_FAST_VEC) != 0 {
                    if insn.vec_tmp != 0xFF {
                        regs[insn.vec_tmp as usize] = v;
                    }
                    if insn.dst_out != 0xFF {
                        outputs[insn.dst_out as usize] = v;
                    }
                } else {
                    if (insn.flags & INSN_FLAG_SAT) != 0 {
                        v = [
                            v[0].clamp(0.0, 1.0),
                            v[1].clamp(0.0, 1.0),
                            v[2].clamp(0.0, 1.0),
                            v[3].clamp(0.0, 1.0),
                        ];
                    }
                    let cond_test = (insn.flags & INSN_FLAG_COND_TEST) != 0;
                    if (insn.flags & INSN_FLAG_COND_UPDATE) != 0 {
                        update_cc(&mut cc, v, u32::from(insn.vec_mask));
                    }
                    if insn.vec_tmp != 0xFF {
                        apply_mask_cond(
                            &mut regs[insn.vec_tmp as usize],
                            v,
                            u32::from(insn.vec_mask),
                            cond_test,
                            u32::from(insn.cond_op),
                            u32::from(insn.cond_swz),
                            cc,
                        );
                    }
                    if insn.dst_out != 0xFF {
                        apply_mask_cond(
                            &mut outputs[insn.dst_out as usize],
                            v,
                            u32::from(insn.vec_mask),
                            cond_test,
                            u32::from(insn.cond_op),
                            u32::from(insn.cond_swz),
                            cc,
                        );
                    }
                }
            }
            if let Some(mut v) = sca_res {
                if (insn.flags & INSN_FLAG_SAT) != 0 {
                    v = [
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                        v[3].clamp(0.0, 1.0),
                    ];
                }
                let cond_test = (insn.flags & INSN_FLAG_COND_TEST) != 0;
                if (insn.flags & INSN_FLAG_COND_UPDATE) != 0 && vec_op == 0 {
                    update_cc(&mut cc, v, u32::from(insn.sca_mask));
                }
                if insn.sca_tmp != 0xFF {
                    apply_mask_cond(
                        &mut regs[insn.sca_tmp as usize],
                        v,
                        u32::from(insn.sca_mask),
                        cond_test,
                        u32::from(insn.cond_op),
                        u32::from(insn.cond_swz),
                        cc,
                    );
                }
                if insn.dst_out != 0xFF && vec_op == 0 {
                    apply_mask_cond(
                        &mut outputs[insn.dst_out as usize],
                        v,
                        u32::from(insn.sca_mask),
                        cond_test,
                        u32::from(insn.cond_op),
                        u32::from(insn.cond_swz),
                        cc,
                    );
                }
            }
        }

        VpOutput {
            pos: outputs[0],
            color: outputs[1],
            uv: [outputs[7][0], outputs[7][1]],
            uv2: [outputs[7][2], outputs[7][3]],
            tex1: outputs[8],
        }
    }
}

#[inline]
fn swizzle_src(val: [f32; 4], src17: u32, abs_flag: bool) -> [f32; 4] {
    let sx = ((src17 >> 14) & 3) as usize;
    let sy = ((src17 >> 12) & 3) as usize;
    let sz = ((src17 >> 10) & 3) as usize;
    let sw = ((src17 >> 8) & 3) as usize;
    let neg = ((src17 >> 16) & 1) != 0;
    let mut out = [val[sx], val[sy], val[sz], val[sw]];
    if abs_flag {
        for c in &mut out {
            *c = c.abs();
        }
    }
    if neg {
        for c in &mut out {
            *c = -*c;
        }
    }
    out
}

#[inline]
fn fetch_src(
    src17: u32,
    abs_flag: bool,
    input_idx: usize,
    const_idx: usize,
    regs: &[[f32; 4]; 32],
    inputs: &[[f32; 4]; 16],
    consts: &[[f32; 4]; VP_MAX_CONSTS],
) -> [f32; 4] {
    let reg_type = src17 & 3;
    let raw = match reg_type {
        1 => {
            let tmp = ((src17 >> 2) & 0x3F) as usize;
            regs[tmp & 31]
        }
        2 => inputs[input_idx & 15],
        3 => {
            if const_idx < VP_MAX_CONSTS {
                consts[const_idx]
            } else {
                [0.0; 4]
            }
        }
        _ => [0.0; 4],
    };
    swizzle_src(raw, src17, abs_flag)
}

#[inline]
fn apply_mask_cond(
    dst: &mut [f32; 4],
    val: [f32; 4],
    mask: u32,
    cond_test: bool,
    cond_op: u32,
    cond_swz: u32,
    cc: [i8; 4],
) {
    let pass = |comp: usize| -> bool {
        if !cond_test {
            return true;
        }
        // cond_swz layout: x=(swz>>6)&3, y=(swz>>4)&3, z=(swz>>2)&3, w=swz&3
        let shift = (3 - comp) * 2;
        let c = cc[((cond_swz >> shift) & 3) as usize];
        match cond_op {
            0 => false,    // FL
            1 => c < 0,    // LT
            2 => c == 0,   // EQ
            3 => c <= 0,   // LE
            4 => c > 0,    // GT
            5 => c != 0,   // NE
            6 => c >= 0,   // GE
            _ => true,     // TR
        }
    };
    if (mask & 8) != 0 && pass(0) {
        dst[0] = val[0];
    }
    if (mask & 4) != 0 && pass(1) {
        dst[1] = val[1];
    }
    if (mask & 2) != 0 && pass(2) {
        dst[2] = val[2];
    }
    if (mask & 1) != 0 && pass(3) {
        dst[3] = val[3];
    }
}

#[inline]
fn update_cc(cc: &mut [i8; 4], val: [f32; 4], mask: u32) {
    let cmp = |v: f32| -> i8 {
        if v < 0.0 {
            -1
        } else if v > 0.0 {
            1
        } else {
            0
        }
    };
    if (mask & 8) != 0 {
        cc[0] = cmp(val[0]);
    }
    if (mask & 4) != 0 {
        cc[1] = cmp(val[1]);
    }
    if (mask & 2) != 0 {
        cc[2] = cmp(val[2]);
    }
    if (mask & 1) != 0 {
        cc[3] = cmp(val[3]);
    }
}

/// Executes an NV40 RSX Vertex Program starting at `start_pc` for one vertex.
pub fn execute_vp(
    program: &[[u32; 4]; VP_MAX_INSNS],
    start_pc: usize,
    inputs: &[[f32; 4]; 16],
    consts: &[[f32; 4]; VP_MAX_CONSTS],
) -> VpOutput {
    static DUMP_VP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dump_vp = *DUMP_VP.get_or_init(|| std::env::var("CELLFORGE_DUMP_VP").is_ok());
    static SEEN_PCS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<usize>>> =
        std::sync::OnceLock::new();
    let do_dump = if dump_vp {
        let mut set = SEEN_PCS
            .get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()))
            .lock()
            .unwrap();
        set.insert(start_pc)
    } else {
        false
    };

    let mut regs = [[0.0f32; 4]; 32];
    let mut outputs = [[0.0f32; 4]; 16];
    outputs[0] = inputs[0];
    outputs[1] = inputs[3];
    outputs[7] = inputs[8];
    let mut addr_reg = [0i32; 4];
    let mut cc = [0i8; 4];

    let mut pc = start_pc % VP_MAX_INSNS;
    for _ in 0..256 {
        let [d0, d1, d2, d3] = program[pc];

        let vec_op = (d1 >> 22) & 0x1F;
        let sca_op = (d1 >> 27) & 0x1F;
        let input_src = ((d1 >> 8) & 0xF) as usize;
        let base_const = ((d1 >> 12) & 0x3FF) as usize;

        // Verified against real PS3 RSX NV40/G70 microcode:
        // d3[1] = indexed_const, d0[1:0] = addr_swz (0=x,1=y,2=z,3=w),
        // d0[9:2] = cond_swz, d0[12:10] = cond_op, d0[13] = cond_test_en, d0[14] = cond_update_en
        let index_const = (d3 & 2) != 0;
        let addr_swz = (d0 & 3) as usize;
        let cond_swz = (d0 >> 2) & 0xFF;
        let cond_op = (d0 >> 10) & 7;
        let cond_test = ((d0 >> 13) & 1) != 0;
        let cond_update = ((d0 >> 14) & 1) != 0;

        let const_src = if index_const {
            (base_const as i32).wrapping_add(addr_reg[addr_swz]).max(0) as usize
        } else {
            base_const
        };

        let s0 = if vec_op != 0 {
            let src0 = ((d1 & 0xFF) << 9) | ((d2 >> 23) & 0x1FF);
            let abs0 = ((d0 >> 21) & 1) != 0;
            fetch_src(src0, abs0, input_src, const_src, &regs, inputs, consts)
        } else {
            [0.0; 4]
        };
        let s1 = if matches!(vec_op, 2 | 4..=12) {
            let src1 = (d2 >> 6) & 0x1FFFF;
            let abs1 = ((d0 >> 22) & 1) != 0;
            fetch_src(src1, abs1, input_src, const_src, &regs, inputs, consts)
        } else {
            [0.0; 4]
        };
        let s2 = if sca_op != 0 || matches!(vec_op, 3 | 4) {
            let src2 = ((d2 & 0x3F) << 11) | ((d3 >> 21) & 0x7FF);
            let abs2 = ((d0 >> 23) & 1) != 0;
            fetch_src(src2, abs2, input_src, const_src, &regs, inputs, consts)
        } else {
            [0.0; 4]
        };

        let sat = ((d0 >> 29) & 1) != 0;
        let clamp_sat = |mut v: [f32; 4]| -> [f32; 4] {
            if sat {
                for c in &mut v {
                    *c = c.clamp(0.0, 1.0);
                }
            }
            v
        };

        // Vector ALU
        let vec_res: Option<[f32; 4]> = match vec_op {
            0 => None, // NOP
            1 => Some(s0), // MOV
            2 => Some([s0[0] * s1[0], s0[1] * s1[1], s0[2] * s1[2], s0[3] * s1[3]]), // MUL
            3 => Some([s0[0] + s2[0], s0[1] + s2[1], s0[2] + s2[2], s0[3] + s2[3]]), // ADD
            4 => Some([
                s0[0].mul_add(s1[0], s2[0]),
                s0[1].mul_add(s1[1], s2[1]),
                s0[2].mul_add(s1[2], s2[2]),
                s0[3].mul_add(s1[3], s2[3]),
            ]), // MAD
            5 => {
                let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2];
                Some([d; 4])
            } // DP3
            6 => {
                let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2] + s1[3];
                Some([d; 4])
            } // DPH
            7 => {
                let d = s0[0] * s1[0] + s0[1] * s1[1] + s0[2] * s1[2] + s0[3] * s1[3];
                Some([d; 4])
            } // DP4
            8 => Some([1.0, s0[1] * s1[1], s0[2], s1[3]]), // DST
            9 => Some([
                s0[0].min(s1[0]),
                s0[1].min(s1[1]),
                s0[2].min(s1[2]),
                s0[3].min(s1[3]),
            ]), // MIN
            10 => Some([
                s0[0].max(s1[0]),
                s0[1].max(s1[1]),
                s0[2].max(s1[2]),
                s0[3].max(s1[3]),
            ]), // MAX
            11 => Some([
                if s0[0] < s1[0] { 1.0 } else { 0.0 },
                if s0[1] < s1[1] { 1.0 } else { 0.0 },
                if s0[2] < s1[2] { 1.0 } else { 0.0 },
                if s0[3] < s1[3] { 1.0 } else { 0.0 },
            ]), // SLT
            12 => Some([
                if s0[0] >= s1[0] { 1.0 } else { 0.0 },
                if s0[1] >= s1[1] { 1.0 } else { 0.0 },
                if s0[2] >= s1[2] { 1.0 } else { 0.0 },
                if s0[3] >= s1[3] { 1.0 } else { 0.0 },
            ]), // SGE
            13 => {
                // ARL: write floor(s0) into address register `a0` under `vec_mask`
                let mask = (d3 >> 13) & 0xF;
                if (mask & 8) != 0 {
                    addr_reg[0] = s0[0].floor() as i32;
                }
                if (mask & 4) != 0 {
                    addr_reg[1] = s0[1].floor() as i32;
                }
                if (mask & 2) != 0 {
                    addr_reg[2] = s0[2].floor() as i32;
                }
                if (mask & 1) != 0 {
                    addr_reg[3] = s0[3].floor() as i32;
                }
                None
            }
            14 => Some([
                s0[0].fract(),
                s0[1].fract(),
                s0[2].fract(),
                s0[3].fract(),
            ]), // FRC
            15 => Some([
                s0[0].floor(),
                s0[1].floor(),
                s0[2].floor(),
                s0[3].floor(),
            ]), // FLR
            _ => None,
        };

        // Scalar ALU (uses s2.x!)
        let sx = s2[0];
        let sca_res: Option<[f32; 4]> = match sca_op {
            0 => None, // NOP
            1 => Some([sx; 4]), // MOV
            2 => Some([if sx != 0.0 { 1.0 / sx } else { 0.0 }; 4]), // RCP
            3 => Some([(if sx != 0.0 { 1.0 / sx } else { 0.0 }).clamp(5.421e-20, 1.884e19); 4]), // RCC
            4 => Some([if sx > 0.0 { 1.0 / sx.sqrt() } else { 0.0 }; 4]), // RSQ
            5 => Some([sx.exp2(); 4]), // EXP
            6 => Some([if sx > 0.0 { sx.log2() } else { -128.0 }; 4]), // LOG
            7 => {
                // LIT
                let x = s2[0].max(0.0);
                let y = s2[1].max(0.0);
                let w = s2[3].clamp(-128.0, 128.0);
                let spec = if x > 0.0 { y.powf(w) } else { 0.0 };
                Some([1.0, x, spec, 1.0])
            }
            13 => Some([if sx > 0.0 { sx.log2() } else { -128.0 }; 4]), // LG2
            14 => Some([sx.exp2(); 4]), // EX2
            15 => Some([sx.sin(); 4]),  // SIN
            16 => Some([sx.cos(); 4]),  // COS
            _ => None,
        };

        let dst_out = ((d3 >> 2) & 0x1F) as usize;
        let vec_tmp = ((d0 >> 15) & 0x3F) as usize;
        let sca_tmp = ((d3 >> 7) & 0x3F) as usize;
        let vec_mask = (d3 >> 13) & 0xF;
        let sca_mask = (d3 >> 17) & 0xF;

        if do_dump {
            eprintln!(
                "[VP start={} pc={}] d0={:08X} d1={:08X} d2={:08X} d3={:08X} | vop={} sop={} in={} c={} idx_c={} a_swz={} cond=({},{},{}) out={} vt={} st={} vm={:X} sm={:X}",
                start_pc, pc, d0, d1, d2, d3, vec_op, sca_op, input_src, base_const, index_const as u8, addr_swz, cond_test as u8, cond_op, cond_update as u8, dst_out, vec_tmp, sca_tmp, vec_mask, sca_mask
            );
        }

        if let Some(v) = vec_res {
            let v = clamp_sat(v);
            if cond_update {
                update_cc(&mut cc, v, vec_mask);
            }
            if vec_tmp < 32 {
                apply_mask_cond(&mut regs[vec_tmp], v, vec_mask, cond_test, cond_op, cond_swz, cc);
            }
            if dst_out < 16 {
                apply_mask_cond(&mut outputs[dst_out], v, vec_mask, cond_test, cond_op, cond_swz, cc);
            }
        }
        if let Some(v) = sca_res {
            let v = clamp_sat(v);
            if cond_update && vec_op == 0 {
                update_cc(&mut cc, v, sca_mask);
            }
            if sca_tmp < 32 {
                apply_mask_cond(&mut regs[sca_tmp], v, sca_mask, cond_test, cond_op, cond_swz, cc);
            }
            if dst_out < 16 && vec_op == 0 {
                apply_mask_cond(&mut outputs[dst_out], v, sca_mask, cond_test, cond_op, cond_swz, cc);
            }
        }

        if (d3 & 1) != 0 {
            break;
        }
        pc = (pc + 1) % VP_MAX_INSNS;
    }

    VpOutput {
        pos: outputs[0],
        color: outputs[1],
        uv: [outputs[7][0], outputs[7][1]],
        uv2: [outputs[7][2], outputs[7][3]],
        tex1: outputs[8],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decoded_vp_matches_interpreter_on_real_nv40_microcode() {
        let mut program = [[0u32; 4]; VP_MAX_INSNS];
        // Real 8-instruction NV40 vertex shader (MUL/MAD matrix transform + UV/color copy)
        let shader: [[u32; 4]; 8] = [
            [0x401F_9C6C, 0x0081_030D, 0x8106_C0C3, 0x6041_FF84],
            [0x0000_1C6C, 0x0080_102A, 0x8107_00C3, 0x6041_DFFC],
            [0x0000_1C6C, 0x0100_0000, 0x0107_00C3, 0x0021_DFFC],
            [0x0000_1C6C, 0x0100_2055, 0x0107_00C3, 0x0021_DFFC],
            [0x0000_1C6C, 0x0100_307F, 0x8104_C0C2, 0x4021_BFFC],
            [0x401F_9C6C, 0x0040_0808, 0x8106_C083, 0x6041_FF9C],
            [0x0000_1C6C, 0x0081_107F, 0x8080_00C3, 0x6040_5FFC],
            [0x401F_9C6C, 0x0040_000D, 0x8086_C083, 0x6041_FF81],
        ];
        for (i, w) in shader.iter().enumerate() {
            program[91 + i] = *w;
        }
        let mut inputs = [[0.0f32; 4]; 16];
        inputs[0] = [1.5, -2.25, 0.5, 1.0];
        inputs[3] = [0.8, 0.6, 0.4, 1.0];
        inputs[8] = [0.25, 0.75, 0.1, 0.9];

        let mut consts = [[0.0f32; 4]; VP_MAX_CONSTS];
        consts[0] = [2.0, 0.0, 0.0, 0.0];
        consts[1] = [0.0, 2.0, 0.0, 0.0];
        consts[2] = [0.0, 0.0, 1.0, 0.0];
        consts[3] = [0.5, -0.5, 0.0, 1.0];
        consts[16] = [1.0, 0.5, 0.25, 1.0];
        consts[17] = [1.0, 1.0, 1.0, 1.0];

        let expected = execute_vp(&program, 91, &inputs, &consts);
        let decoded = DecodedVp::decode(&program, 91);
        assert!(decoded.jit.is_some(), "real Rayman Legends VP should JIT-compile to SSE2");
        let actual = decoded.execute(&inputs, &consts);

        for i in 0..4 {
            assert!((actual.pos[i] - expected.pos[i]).abs() < 1e-5, "pos[{i}] mismatch");
            assert!((actual.color[i] - expected.color[i]).abs() < 1e-5, "color[{i}] mismatch");
            assert!((actual.tex1[i] - expected.tex1[i]).abs() < 1e-5, "tex1[{i}] mismatch");
        }
        for i in 0..2 {
            assert!((actual.uv[i] - expected.uv[i]).abs() < 1e-5, "uv[{i}] mismatch");
            assert!((actual.uv2[i] - expected.uv2[i]).abs() < 1e-5, "uv2[{i}] mismatch");
        }
    }

    #[test]
    fn test_vp_jit_matches_interpreter_with_sin_cos_and_partial_masks() {
        let mut program = [[0u32; 4]; VP_MAX_INSNS];
        // Real 21-instruction Rayman Legends sprite rotation VP (start=0, uses MUL, ADD, MAD, SIN, COS, partial masks)
        let shader: [[u32; 4]; 21] = [
            [0x0000_1C6C, 0x0101_3000, 0x01AA_80CA, 0xA061_1FFC],
            [0x0000_1C6C, 0x00C0_0A55, 0x0106_C080, 0x0021_1FFC],
            [0x0000_1C6C, 0x0100_0900, 0x0084_0097, 0x4041_9FFC],
            [0x0000_9C6C, 0x00C1_3A7F, 0x8186_C09F, 0xE040_9FFC],
            [0x401F_9C6C, 0x8081_030D, 0x8106_C0C0, 0x0031_E004],
            [0x001F_9C6C, 0x7800_000D, 0x8106_C08A, 0xA028_007C],
            [0x0000_1C6C, 0x8080_0A00, 0x0080_008A, 0xA0B1_00FC],
            [0x0000_1C6C, 0x7880_0A2A, 0x8115_404A, 0xA0A8_80FC],
            [0x0000_1C6C, 0x0080_0000, 0x0295_4043, 0x6040_5FFC],
            [0x0000_1C6C, 0x0080_002A, 0x8095_4143, 0x6040_9FFC],
            [0x0000_1C6C, 0x0100_0000, 0x0080_016A, 0xA020_9FFC],
            [0x0000_1C6C, 0x0100_0000, 0x0095_4155, 0x4021_1FFC],
            [0x0000_1C6C, 0x00C0_002A, 0x8106_C080, 0x0020_5FFC],
            [0x0000_1C6C, 0x00C0_0000, 0x0106_C08A, 0xA021_1FFC],
            [0x0000_9C6C, 0x0080_1055, 0x0087_00C3, 0x6041_DFFC],
            [0x0000_1C6C, 0x0100_0000, 0x0087_00C3, 0x00A1_DFFC],
            [0x0000_1C6C, 0x0100_2055, 0x0107_00C3, 0x0021_DFFC],
            [0x0000_1C6C, 0x00C0_3009, 0x8186_C082, 0x4021_BFFC],
            [0x401F_9C6C, 0x0040_0808, 0x8106_C083, 0x6041_FF9C],
            [0x0000_1C6C, 0x0081_107F, 0x8080_00C3, 0x6040_5FFC],
            [0x401F_9C6C, 0x0040_000D, 0x8086_C083, 0x6041_FF81],
        ];
        for (i, w) in shader.iter().enumerate() {
            program[i] = *w;
        }
        let mut inputs = [[0.0f32; 4]; 16];
        inputs[0] = [1.5, -2.25, 0.5, 1.0];
        inputs[3] = [0.8, 0.6, 0.4, 1.0];
        inputs[8] = [0.25, 0.75, 0.1, 0.9];
        inputs[9] = [0.3, 0.7, 1.1, 0.5];
        inputs[10] = [0.5, -0.5, 0.25, 1.25];

        let mut consts = [[0.0f32; 4]; VP_MAX_CONSTS];
        consts[0] = [1.2, 0.1, 0.0, 0.0];
        consts[1] = [-0.1, 1.3, 0.0, 0.0];
        consts[2] = [0.0, 0.0, 1.0, 0.0];
        consts[3] = [0.5, -0.5, 0.0, 1.0];
        consts[16] = [1.0, 0.5, 0.25, 1.0];
        consts[17] = [1.0, 1.0, 1.0, 1.0];
        consts[19] = [0.2, 0.4, 0.6, 0.8];

        let expected = execute_vp(&program, 0, &inputs, &consts);
        let decoded = DecodedVp::decode(&program, 0);
        assert!(decoded.jit.is_some(), "SIN/COS Rayman Legends VP should JIT-compile to SSE2");
        let actual = decoded.execute(&inputs, &consts);

        for i in 0..4 {
            assert!((actual.pos[i] - expected.pos[i]).abs() < 2e-3, "pos[{i}] mismatch: {} vs {}", actual.pos[i], expected.pos[i]);
            assert!((actual.color[i] - expected.color[i]).abs() < 2e-3, "color[{i}] mismatch");
        }
        for i in 0..2 {
            assert!((actual.uv[i] - expected.uv[i]).abs() < 2e-3, "uv[{i}] mismatch");
            assert!((actual.uv2[i] - expected.uv2[i]).abs() < 2e-3, "uv2[{i}] mismatch");
        }
    }
}
