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
