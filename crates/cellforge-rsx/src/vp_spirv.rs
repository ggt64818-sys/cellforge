//! Pure-Rust NV40 / PS3 RSX Vertex Program -> SPIR-V 1.0 compiler for Vulkan GPU execution.
//!
//! Compiles `DecodedVp` microcode directly into a Vulkan vertex shader SPIR-V module that
//! pulls raw big-endian vertex attributes from a host-visible Storage Buffer (`set 2, binding 1`),
//! reads `vp_consts` from `set 2, binding 0`, reads per-draw metadata from `set 2, binding 2`
//! indexed by a 4-byte `draw_id` push constant, executes the NV40 VLIW shader natively on GPU,
//! and outputs `(gl_Position, out_uv, out_uv2, out_col)` matching `build_rsx_hw_frag_spv()`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use crate::spirv::SPIRV_MAGIC;
use crate::vp::{
    DecodedSrc, DecodedVpInsn, INSN_FLAG_COND_TEST, INSN_FLAG_COND_UPDATE, INSN_FLAG_SAT,
    SRC_CONST_DIRECT, SRC_CONST_INDEXED, SRC_FLAG_ABS, SRC_FLAG_ID_SWZ, SRC_FLAG_NEG, SRC_INPUT,
    SRC_TEMP, VP_MAX_CONSTS,
};

const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V Opcodes
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT: u16 = 43;
const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_PARAMETER: u16 = 55;
const OP_FUNCTION_END: u16 = 56;
const OP_FUNCTION_CALL: u16 = 57;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_VECTOR_SHUFFLE: u16 = 79;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_CONVERT_F_TO_S: u16 = 110;
const OP_CONVERT_S_TO_F: u16 = 111;
const OP_CONVERT_U_TO_F: u16 = 112;
const OP_BITCAST: u16 = 124;
const OP_FNEGATE: u16 = 127;
const OP_IADD: u16 = 128;
const OP_FADD: u16 = 129;
const OP_ISUB: u16 = 130;
const OP_FSUB: u16 = 131;
const OP_IMUL: u16 = 132;
const OP_FMUL: u16 = 133;
const OP_FDIV: u16 = 136;
const OP_DOT: u16 = 148;
const OP_SELECT: u16 = 169;
const OP_IEQUAL: u16 = 170;
const OP_ULESS_THAN: u16 = 176;
const OP_FORD_EQUAL: u16 = 180;
const OP_FUNORD_NOT_EQUAL: u16 = 183;
const OP_FORD_LESS_THAN: u16 = 184;
const OP_FORD_GREATER_THAN: u16 = 186;
const OP_FORD_LESS_THAN_EQUAL: u16 = 188;
const OP_FORD_GREATER_THAN_EQUAL: u16 = 190;
const OP_LOGICAL_AND: u16 = 167;
const OP_ALL: u16 = 155;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_SWITCH: u16 = 251;
const OP_RETURN: u16 = 253;
const OP_RETURN_VALUE: u16 = 254;

// GLSL.std.450 extended instructions
const GLSL_FABS: u32 = 4;
const GLSL_FLOOR: u32 = 8;
const GLSL_FRACT: u32 = 10;
const GLSL_SIN: u32 = 13;
const GLSL_COS: u32 = 14;
const GLSL_EXP2: u32 = 29;
const GLSL_LOG2: u32 = 30;
const GLSL_INV_SQRT: u32 = 32;
const GLSL_FMIN: u32 = 37;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_UNPACK_HALF_2X16: u32 = 62;
const GLSL_SMIN: u32 = 39;
const GLSL_SMAX: u32 = 42;

// Storage Classes
const SC_INPUT: u32 = 1;
const SC_UNIFORM: u32 = 2; // BufferBlock SSBO in SPIR-V 1.0
const SC_OUTPUT: u32 = 3;
const SC_FUNCTION: u32 = 7;
const SC_PUSH_CONSTANT: u32 = 9;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;
const BUILTIN_VERTEX_INDEX: u32 = 42;

const MODEL_VERTEX: u32 = 0;

struct SpvMod {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvMod {
    fn new() -> Self {
        Self {
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, 0, 0],
            next_id: 1,
        }
    }

    #[inline]
    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    #[inline]
    fn op(&mut self, opcode: u16, operands: &[u32]) {
        let wc = (operands.len() + 1) as u32;
        self.words.push((wc << 16) | u32::from(opcode));
        self.words.extend_from_slice(operands);
    }

    fn encode_str(s: &str) -> Vec<u32> {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        while bytes.len() % 4 != 0 {
            bytes.push(0);
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn ext_inst_import(&mut self, name: &str) -> u32 {
        let res = self.id();
        let mut ops = vec![res];
        ops.extend(Self::encode_str(name));
        self.op(OP_EXT_INST_IMPORT, &ops);
        res
    }

    fn entry_point(&mut self, model: u32, func: u32, name: &str, interface: &[u32]) {
        let mut ops = vec![model, func];
        ops.extend(Self::encode_str(name));
        ops.extend_from_slice(interface);
        self.op(OP_ENTRY_POINT, &ops);
    }

    fn finish(mut self) -> Vec<u32> {
        self.words[3] = self.next_id;
        self.words
    }
}

/// Returns `true` if all instructions in `insns` are supported by the SPIR-V compiler.
pub(crate) fn can_compile_spirv(insns: &[DecodedVpInsn]) -> bool {
    if insns.is_empty() {
        return false;
    }
    for insn in insns {
        let vec_ok = matches!(insn.vec_op, 0..=7 | 9..=31);
        let sca_ok = matches!(insn.sca_op, 0 | 1 | 2 | 4 | 13..=16);
        if !vec_ok || !sca_ok {
            return false;
        }
    }
    true
}

/// Compiles (or retrieves cached) SPIR-V 1.0 vertex shader for `DecodedVp`.
pub(crate) fn get_or_compile_vp_spirv(
    prog_hash: u64,
    insns: &[DecodedVpInsn],
    max_reg_plus1: usize,
    inputs_mask: u16,
) -> Option<Arc<Vec<u32>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Option<Arc<Vec<u32>>>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&prog_hash) {
            return hit.clone();
        }
    }
    let compiled = compile_vp_spirv_uncached(insns, max_reg_plus1, inputs_mask).map(Arc::new);
    if let Ok(mut guard) = cache.lock() {
        guard.insert(prog_hash, compiled.clone());
    }
    compiled
}

fn compile_vp_spirv_uncached(
    insns: &[DecodedVpInsn],
    max_reg_plus1: usize,
    inputs_mask: u16,
) -> Option<Vec<u32>> {
    if !can_compile_spirv(insns) {
        return None;
    }
    let mut b = SpvMod::new();

    // 1. Capabilities & ExtInstImport & MemoryModel
    b.op(OP_CAPABILITY, &[1]); // Shader
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.op(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450

    // Pre-allocate interface & function IDs
    let main_fn = b.id();
    let fn_read_u8 = b.id();
    let fn_read_u16 = b.id();
    let fn_read_u32 = b.id();
    let fn_fetch_attr = b.id();

    let in_vtx_idx = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let out_uv2 = b.id();
    let out_col = b.id();

    let pc_struct = b.id();
    let pc_var = b.id();

    let t_consts_arr = b.id();
    let s_consts = b.id();
    let var_consts = b.id();

    let t_data_arr = b.id();
    let s_data = b.id();
    let var_data = b.id();

    let s_attr_desc = b.id();
    let t_attr_arr16 = b.id();
    let s_draw_uniform = b.id();
    let t_draws_arr = b.id();
    let s_draws = b.id();
    let var_draws = b.id();

    // 2. EntryPoint
    b.entry_point(
        MODEL_VERTEX,
        main_fn,
        "main",
        &[in_vtx_idx, out_pos, out_uv, out_uv2, out_col],
    );

    // 3. Decorations
    b.op(OP_DECORATE, &[in_vtx_idx, DEC_BUILTIN, BUILTIN_VERTEX_INDEX]);
    b.op(OP_DECORATE, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_uv2, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 2]);

    // Push constant: struct { uint draw_id; }
    b.op(OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[pc_struct, 0, DEC_OFFSET, 0]);

    // SSBO 0 (set 2, binding 0): VpConsts { vec4 c[]; }
    b.op(OP_DECORATE, &[t_consts_arr, DEC_ARRAY_STRIDE, 16]);
    b.op(OP_DECORATE, &[s_consts, DEC_BUFFER_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[s_consts, 0, DEC_OFFSET, 0]);
    b.op(OP_DECORATE, &[var_consts, DEC_DESCRIPTOR_SET, 2]);
    b.op(OP_DECORATE, &[var_consts, DEC_BINDING, 0]);
    b.op(OP_DECORATE, &[var_consts, DEC_NON_WRITABLE]);

    // SSBO 1 (set 2, binding 1): VpData { uint u[]; }
    b.op(OP_DECORATE, &[t_data_arr, DEC_ARRAY_STRIDE, 4]);
    b.op(OP_DECORATE, &[s_data, DEC_BUFFER_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[s_data, 0, DEC_OFFSET, 0]);
    b.op(OP_DECORATE, &[var_data, DEC_DESCRIPTOR_SET, 2]);
    b.op(OP_DECORATE, &[var_data, DEC_BINDING, 1]);
    b.op(OP_DECORATE, &[var_data, DEC_NON_WRITABLE]);

    // SSBO 2 (set 2, binding 2): VpDraws { GpuDrawUniform d[]; }
    b.op(OP_MEMBER_DECORATE, &[s_attr_desc, 0, DEC_OFFSET, 0]);
    b.op(OP_MEMBER_DECORATE, &[s_attr_desc, 1, DEC_OFFSET, 4]);
    b.op(OP_MEMBER_DECORATE, &[s_attr_desc, 2, DEC_OFFSET, 8]);
    b.op(OP_MEMBER_DECORATE, &[s_attr_desc, 3, DEC_OFFSET, 12]);
    b.op(OP_DECORATE, &[t_attr_arr16, DEC_ARRAY_STRIDE, 16]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 0, DEC_OFFSET, 0]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 1, DEC_OFFSET, 256]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 2, DEC_OFFSET, 272]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 3, DEC_OFFSET, 288]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 4, DEC_OFFSET, 304]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 5, DEC_OFFSET, 308]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 6, DEC_OFFSET, 312]);
    b.op(OP_MEMBER_DECORATE, &[s_draw_uniform, 7, DEC_OFFSET, 316]);
    b.op(OP_DECORATE, &[t_draws_arr, DEC_ARRAY_STRIDE, 320]);
    b.op(OP_DECORATE, &[s_draws, DEC_BUFFER_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[s_draws, 0, DEC_OFFSET, 0]);
    b.op(OP_DECORATE, &[var_draws, DEC_DESCRIPTOR_SET, 2]);
    b.op(OP_DECORATE, &[var_draws, DEC_BINDING, 2]);
    b.op(OP_DECORATE, &[var_draws, DEC_NON_WRITABLE]);

    // 4. Types, Constants, Global Variables
    let t_void = b.id();
    let t_bool = b.id();
    let t_b4 = b.id();
    let t_u32 = b.id();
    let t_i32 = b.id();
    let t_f32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_BOOL, &[t_bool]);
    b.op(OP_TYPE_VECTOR, &[t_b4, t_bool, 4]);
    b.op(OP_TYPE_INT, &[t_u32, 32, 0]);
    b.op(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);

    // Integer constants (needed before OpTypeArray)
    let c_u0 = b.id();
    let c_u1 = b.id();
    let c_u2 = b.id();
    let c_u3 = b.id();
    let c_u4 = b.id();
    let c_u5 = b.id();
    let c_u6 = b.id();
    let c_u8 = b.id();
    let c_u16 = b.id();
    let c_u24 = b.id();
    let c_u255 = b.id();
    let c_i0 = b.id();
    let c_i1 = b.id();
    let c_i16 = b.id();
    let c_i_max_const = b.id();

    b.op(OP_CONSTANT, &[t_u32, c_u0, 0]);
    b.op(OP_CONSTANT, &[t_u32, c_u1, 1]);
    b.op(OP_CONSTANT, &[t_u32, c_u2, 2]);
    b.op(OP_CONSTANT, &[t_u32, c_u3, 3]);
    b.op(OP_CONSTANT, &[t_u32, c_u4, 4]);
    b.op(OP_CONSTANT, &[t_u32, c_u5, 5]);
    b.op(OP_CONSTANT, &[t_u32, c_u6, 6]);
    b.op(OP_CONSTANT, &[t_u32, c_u8, 8]);
    b.op(OP_CONSTANT, &[t_u32, c_u16, 16]);
    b.op(OP_CONSTANT, &[t_u32, c_u24, 24]);
    b.op(OP_CONSTANT, &[t_u32, c_u255, 255]);
    b.op(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.op(OP_CONSTANT, &[t_i32, c_i1, 1]);
    b.op(OP_CONSTANT, &[t_i32, c_i16, 16]);
    b.op(OP_CONSTANT, &[t_i32, c_i_max_const, (VP_MAX_CONSTS as u32) - 1]);

    // Float constants
    let c_f0 = b.id();
    let c_f1 = b.id();
    let c_f2 = b.id();
    let c_fm2 = b.id();
    let c_feps = b.id();
    let c_finv255 = b.id();
    let c_finv32767 = b.id();
    let c_v4_zero = b.id();
    let c_v4_one = b.id();
    let c_v4_0001 = b.id();

    b.op(OP_CONSTANT, &[t_f32, c_f0, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_f1, 1.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_f2, 2.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_fm2, (-2.0f32).to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_feps, 1e-6f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_finv255, (1.0f32 / 255.0).to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_finv32767, (1.0f32 / 32767.0).to_bits()]);
    b.op(OP_CONSTANT_COMPOSITE, &[t_v4, c_v4_zero, c_f0, c_f0, c_f0, c_f0]);
    b.op(OP_CONSTANT_COMPOSITE, &[t_v4, c_v4_one, c_f1, c_f1, c_f1, c_f1]);
    b.op(OP_CONSTANT_COMPOSITE, &[t_v4, c_v4_0001, c_f0, c_f0, c_f0, c_f1]);

    // Struct & Array types
    b.op(OP_TYPE_STRUCT, &[pc_struct, t_u32]);
    b.op(OP_TYPE_RUNTIME_ARRAY, &[t_consts_arr, t_v4]);
    b.op(OP_TYPE_STRUCT, &[s_consts, t_consts_arr]);
    b.op(OP_TYPE_RUNTIME_ARRAY, &[t_data_arr, t_u32]);
    b.op(OP_TYPE_STRUCT, &[s_data, t_data_arr]);
    b.op(OP_TYPE_STRUCT, &[s_attr_desc, t_u32, t_u32, t_u32, t_u32]);
    b.op(OP_TYPE_ARRAY, &[t_attr_arr16, s_attr_desc, c_u16]);
    b.op(
        OP_TYPE_STRUCT,
        &[s_draw_uniform, t_attr_arr16, t_v4, t_v4, t_v4, t_u32, t_u32, t_u32, t_u32],
    );
    b.op(OP_TYPE_RUNTIME_ARRAY, &[t_draws_arr, s_draw_uniform]);
    b.op(OP_TYPE_STRUCT, &[s_draws, t_draws_arr]);

    // Function types
    let t_fn_void = b.id();
    let t_fn_u32_u32 = b.id();
    let t_fn_fetch = b.id();
    b.op(OP_TYPE_FUNCTION, &[t_fn_void, t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn_u32_u32, t_u32, t_u32]);
    b.op(OP_TYPE_FUNCTION, &[t_fn_fetch, t_v4, t_u32, t_u32, t_u32, t_v4]);

    // Pointer types
    let p_in_i32 = b.id();
    let p_out_v2 = b.id();
    let p_out_v4 = b.id();
    let p_pc_struct = b.id();
    let p_pc_u32 = b.id();
    let p_uni_consts = b.id();
    let p_uni_data = b.id();
    let p_uni_draws = b.id();
    let p_uni_v4 = b.id();
    let p_uni_u32 = b.id();
    let p_fn_v4 = b.id();
    let p_fn_f32 = b.id();
    let p_fn_u32 = b.id();

    b.op(OP_TYPE_POINTER, &[p_in_i32, SC_INPUT, t_i32]);
    b.op(OP_TYPE_POINTER, &[p_out_v2, SC_OUTPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_pc_struct, SC_PUSH_CONSTANT, pc_struct]);
    b.op(OP_TYPE_POINTER, &[p_pc_u32, SC_PUSH_CONSTANT, t_u32]);
    b.op(OP_TYPE_POINTER, &[p_uni_consts, SC_UNIFORM, s_consts]);
    b.op(OP_TYPE_POINTER, &[p_uni_data, SC_UNIFORM, s_data]);
    b.op(OP_TYPE_POINTER, &[p_uni_draws, SC_UNIFORM, s_draws]);
    b.op(OP_TYPE_POINTER, &[p_uni_v4, SC_UNIFORM, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_uni_u32, SC_UNIFORM, t_u32]);
    b.op(OP_TYPE_POINTER, &[p_fn_v4, SC_FUNCTION, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_fn_f32, SC_FUNCTION, t_f32]);
    b.op(OP_TYPE_POINTER, &[p_fn_u32, SC_FUNCTION, t_u32]);

    // Global Variables
    b.op(OP_VARIABLE, &[p_in_i32, in_vtx_idx, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_pos, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv2, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_pc_struct, pc_var, SC_PUSH_CONSTANT]);
    b.op(OP_VARIABLE, &[p_uni_consts, var_consts, SC_UNIFORM]);
    b.op(OP_VARIABLE, &[p_uni_data, var_data, SC_UNIFORM]);
    b.op(OP_VARIABLE, &[p_uni_draws, var_draws, SC_UNIFORM]);

    // Pre-create slot index constants 0..16 and constant offsets used by direct consts
    let mut u_consts: HashMap<u32, u32> = HashMap::new();
    for (v, id) in [
        (0, c_u0), (1, c_u1), (2, c_u2), (3, c_u3), (4, c_u4), (5, c_u5), (6, c_u6),
        (8, c_u8), (16, c_u16), (24, c_u24), (255, c_u255),
    ] {
        u_consts.insert(v, id);
    }
    let mut i_consts: HashMap<i32, u32> = HashMap::new();
    i_consts.insert(0, c_i0);
    i_consts.insert(1, c_i1);
    i_consts.insert(16, c_i16);
    i_consts.insert((VP_MAX_CONSTS as i32) - 1, c_i_max_const);

    // Ensure all slot indices 0..16 and all VP constant indices exist in the global constant section
    for s in 0u32..16 {
        u_consts.entry(s).or_insert_with(|| {
            let id = b.id();
            b.op(OP_CONSTANT, &[t_u32, id, s]);
            id
        });
    }
    for insn in insns {
        for src in [insn.s0, insn.s1, insn.s2] {
            if src.kind == SRC_CONST_DIRECT {
                let ci = u32::from(src.idx);
                u_consts.entry(ci).or_insert_with(|| {
                    let id = b.id();
                    b.op(OP_CONSTANT, &[t_u32, id, ci]);
                    id
                });
            } else if src.kind == SRC_CONST_INDEXED {
                let ci = i32::from(src.idx);
                i_consts.entry(ci).or_insert_with(|| {
                    let id = b.id();
                    b.op(OP_CONSTANT, &[t_i32, id, ci as u32]);
                    id
                });
            }
        }
    }

    // =========================================================================
    // Helper Function 1: read_u8(uint byte_off) -> uint
    // =========================================================================
    {
        let p_off = b.id();
        let lbl = b.id();
        let w_idx = b.id();
        let b_in_w = b.id();
        let shift = b.id();
        let ptr = b.id();
        let word = b.id();
        let shifted = b.id();
        let masked = b.id();

        b.op(OP_FUNCTION, &[t_u32, fn_read_u8, 0, t_fn_u32_u32]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_off]);
        b.op(OP_LABEL, &[lbl]);
        b.op(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, w_idx, p_off, c_u2]);
        b.op(OP_BITWISE_AND, &[t_u32, b_in_w, p_off, c_u3]);
        b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, shift, b_in_w, c_u3]);
        b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr, var_data, c_i0, w_idx]);
        b.op(OP_LOAD, &[t_u32, word, ptr]);
        b.op(OP_SHIFT_RIGHT_LOGICAL, &[t_u32, shifted, word, shift]);
        b.op(OP_BITWISE_AND, &[t_u32, masked, shifted, c_u255]);
        b.op(OP_RETURN_VALUE, &[masked]);
        b.op(OP_FUNCTION_END, &[]);
    }

    // =========================================================================
    // Helper Function 2: read_u16_be(uint byte_off) -> uint
    // =========================================================================
    {
        let p_off = b.id();
        let lbl = b.id();
        let b0 = b.id();
        let off1 = b.id();
        let b1 = b.id();
        let hi = b.id();
        let res = b.id();

        b.op(OP_FUNCTION, &[t_u32, fn_read_u16, 0, t_fn_u32_u32]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_off]);
        b.op(OP_LABEL, &[lbl]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b0, fn_read_u8, p_off]);
        b.op(OP_IADD, &[t_u32, off1, p_off, c_u1]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b1, fn_read_u8, off1]);
        b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, hi, b0, c_u8]);
        b.op(OP_BITWISE_OR, &[t_u32, res, hi, b1]);
        b.op(OP_RETURN_VALUE, &[res]);
        b.op(OP_FUNCTION_END, &[]);
    }

    // =========================================================================
    // Helper Function 3: read_u32_be(uint byte_off) -> uint
    // =========================================================================
    {
        let p_off = b.id();
        let lbl = b.id();
        let b0 = b.id();
        let off1 = b.id();
        let b1 = b.id();
        let off2 = b.id();
        let b2 = b.id();
        let off3 = b.id();
        let b3 = b.id();
        let s0 = b.id();
        let s1 = b.id();
        let s2 = b.id();
        let o01 = b.id();
        let o012 = b.id();
        let res = b.id();

        b.op(OP_FUNCTION, &[t_u32, fn_read_u32, 0, t_fn_u32_u32]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_off]);
        b.op(OP_LABEL, &[lbl]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b0, fn_read_u8, p_off]);
        b.op(OP_IADD, &[t_u32, off1, p_off, c_u1]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b1, fn_read_u8, off1]);
        b.op(OP_IADD, &[t_u32, off2, p_off, c_u2]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b2, fn_read_u8, off2]);
        b.op(OP_IADD, &[t_u32, off3, p_off, c_u3]);
        b.op(OP_FUNCTION_CALL, &[t_u32, b3, fn_read_u8, off3]);
        b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, s0, b0, c_u24]);
        b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, s1, b1, c_u16]);
        b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, s2, b2, c_u8]);
        b.op(OP_BITWISE_OR, &[t_u32, o01, s0, s1]);
        b.op(OP_BITWISE_OR, &[t_u32, o012, o01, s2]);
        b.op(OP_BITWISE_OR, &[t_u32, res, o012, b3]);
        b.op(OP_RETURN_VALUE, &[res]);
        b.op(OP_FUNCTION_END, &[]);
    }

    // =========================================================================
    // Helper Function 4: fetch_attr(draw_id, slot, rel_vtx, default_val) -> vec4
    // =========================================================================
    {
        let p_draw = b.id();
        let p_slot = b.id();
        let p_vtx = b.id();
        let p_def = b.id();

        let lbl_entry = b.id();
        let var_res = b.id();
        let var_c = b.id();

        let lbl_loop_hdr = b.id();
        let lbl_loop_body = b.id();
        let lbl_loop_cont = b.id();
        let lbl_loop_merge = b.id();

        let lbl_sw_f32 = b.id();
        let lbl_sw_f16 = b.id();
        let lbl_sw_u8n = b.id();
        let lbl_sw_s1 = b.id();
        let lbl_sw_s32k = b.id();
        let lbl_sw_u8 = b.id();
        let lbl_sw_merge = b.id();

        b.op(OP_FUNCTION, &[t_v4, fn_fetch_attr, 0, t_fn_fetch]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_draw]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_slot]);
        b.op(OP_FUNCTION_PARAMETER, &[t_u32, p_vtx]);
        b.op(OP_FUNCTION_PARAMETER, &[t_v4, p_def]);

        b.op(OP_LABEL, &[lbl_entry]);
        b.op(OP_VARIABLE, &[p_fn_v4, var_res, SC_FUNCTION]);
        b.op(OP_VARIABLE, &[p_fn_u32, var_c, SC_FUNCTION]);
        b.op(OP_STORE, &[var_res, p_def]);
        b.op(OP_STORE, &[var_c, c_u0]);

        // Load desc: byte_offset(0), stride(1), vtype(2), size(3)
        let ptr_boff = b.id();
        let ptr_str = b.id();
        let ptr_vt = b.id();
        let ptr_sz = b.id();
        let boff = b.id();
        let stride = b.id();
        let vtype = b.id();
        let size = b.id();
        let vtx_off = b.id();
        let base_byte = b.id();

        b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_boff, var_draws, c_i0, p_draw, c_u0, p_slot, c_u0]);
        b.op(OP_LOAD, &[t_u32, boff, ptr_boff]);
        b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_str, var_draws, c_i0, p_draw, c_u0, p_slot, c_u1]);
        b.op(OP_LOAD, &[t_u32, stride, ptr_str]);
        b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_vt, var_draws, c_i0, p_draw, c_u0, p_slot, c_u2]);
        b.op(OP_LOAD, &[t_u32, vtype, ptr_vt]);
        b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_sz, var_draws, c_i0, p_draw, c_u0, p_slot, c_u3]);
        b.op(OP_LOAD, &[t_u32, size, ptr_sz]);
        b.op(OP_IMUL, &[t_u32, vtx_off, p_vtx, stride]);
        b.op(OP_IADD, &[t_u32, base_byte, boff, vtx_off]);

        // If vtype == 0, loop won't run if we branch straight to loop_merge or check size
        let vt_is_zero = b.id();
        let eff_size = b.id();
        b.op(OP_IEQUAL, &[t_bool, vt_is_zero, vtype, c_u0]);
        b.op(OP_SELECT, &[t_u32, eff_size, vt_is_zero, c_u0, size]);
        b.op(OP_BRANCH, &[lbl_loop_hdr]);

        // Loop header: while (c < eff_size)
        b.op(OP_LABEL, &[lbl_loop_hdr]);
        let cur_c = b.id();
        let cond = b.id();
        b.op(OP_LOAD, &[t_u32, cur_c, var_c]);
        b.op(OP_ULESS_THAN, &[t_bool, cond, cur_c, eff_size]);
        b.op(OP_LOOP_MERGE, &[lbl_loop_merge, lbl_loop_cont, 0]);
        b.op(OP_BRANCH_CONDITIONAL, &[cond, lbl_loop_body, lbl_loop_merge]);

        // Loop body: switch (vtype)
        b.op(OP_LABEL, &[lbl_loop_body]);
        let dst_ptr = b.id();
        b.op(OP_ACCESS_CHAIN, &[p_fn_f32, dst_ptr, var_res, cur_c]);
        b.op(OP_SELECTION_MERGE, &[lbl_sw_merge, 0]);
        b.op(
            OP_SWITCH,
            &[
                vtype,
                lbl_sw_merge,
                2, lbl_sw_f32,
                3, lbl_sw_f16,
                4, lbl_sw_u8n,
                1, lbl_sw_s1,
                5, lbl_sw_s32k,
                7, lbl_sw_u8,
            ],
        );

        // Case 2: F32
        b.op(OP_LABEL, &[lbl_sw_f32]);
        {
            let coff = b.id();
            let addr = b.id();
            let raw = b.id();
            let fval = b.id();
            b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, coff, cur_c, c_u2]);
            b.op(OP_IADD, &[t_u32, addr, base_byte, coff]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u32, addr]);
            b.op(OP_BITCAST, &[t_f32, fval, raw]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }
        // Case 3: F16 (via GLSL.std.450 UnpackHalf2x16)
        b.op(OP_LABEL, &[lbl_sw_f16]);
        {
            let coff = b.id();
            let addr = b.id();
            let raw = b.id();
            let v2 = b.id();
            let fval = b.id();
            b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, coff, cur_c, c_u1]);
            b.op(OP_IADD, &[t_u32, addr, base_byte, coff]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u16, addr]);
            b.op(OP_EXT_INST, &[t_v2, v2, glsl, GLSL_UNPACK_HALF_2X16, raw]);
            b.op(OP_COMPOSITE_EXTRACT, &[t_f32, fval, v2, 0]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }
        // Case 4: U8 normalized
        b.op(OP_LABEL, &[lbl_sw_u8n]);
        {
            let addr = b.id();
            let raw = b.id();
            let flt = b.id();
            let fval = b.id();
            b.op(OP_IADD, &[t_u32, addr, base_byte, cur_c]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u8, addr]);
            b.op(OP_CONVERT_U_TO_F, &[t_f32, flt, raw]);
            b.op(OP_FMUL, &[t_f32, fval, flt, c_finv255]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }
        // Case 1: S1 normalized i16
        b.op(OP_LABEL, &[lbl_sw_s1]);
        {
            let coff = b.id();
            let addr = b.id();
            let raw = b.id();
            let raw_i = b.id();
            let s16 = b.id();
            let flt = b.id();
            let fval = b.id();
            b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, coff, cur_c, c_u1]);
            b.op(OP_IADD, &[t_u32, addr, base_byte, coff]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u16, addr]);
            b.op(OP_BITCAST, &[t_i32, raw_i, raw]);
            b.op(OP_BIT_FIELD_S_EXTRACT, &[t_i32, s16, raw_i, c_i0, c_i16]);
            b.op(OP_CONVERT_S_TO_F, &[t_f32, flt, s16]);
            b.op(OP_FMUL, &[t_f32, fval, flt, c_finv32767]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }
        // Case 5: S32K raw i16
        b.op(OP_LABEL, &[lbl_sw_s32k]);
        {
            let coff = b.id();
            let addr = b.id();
            let raw = b.id();
            let raw_i = b.id();
            let s16 = b.id();
            let fval = b.id();
            b.op(OP_SHIFT_LEFT_LOGICAL, &[t_u32, coff, cur_c, c_u1]);
            b.op(OP_IADD, &[t_u32, addr, base_byte, coff]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u16, addr]);
            b.op(OP_BITCAST, &[t_i32, raw_i, raw]);
            b.op(OP_BIT_FIELD_S_EXTRACT, &[t_i32, s16, raw_i, c_i0, c_i16]);
            b.op(OP_CONVERT_S_TO_F, &[t_f32, fval, s16]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }
        // Case 7: U8 raw
        b.op(OP_LABEL, &[lbl_sw_u8]);
        {
            let addr = b.id();
            let raw = b.id();
            let fval = b.id();
            b.op(OP_IADD, &[t_u32, addr, base_byte, cur_c]);
            b.op(OP_FUNCTION_CALL, &[t_u32, raw, fn_read_u8, addr]);
            b.op(OP_CONVERT_U_TO_F, &[t_f32, fval, raw]);
            b.op(OP_STORE, &[dst_ptr, fval]);
            b.op(OP_BRANCH, &[lbl_sw_merge]);
        }

        // Switch merge -> loop continue
        b.op(OP_LABEL, &[lbl_sw_merge]);
        b.op(OP_BRANCH, &[lbl_loop_cont]);

        // Loop continue: c += 1
        b.op(OP_LABEL, &[lbl_loop_cont]);
        let next_c = b.id();
        b.op(OP_IADD, &[t_u32, next_c, cur_c, c_u1]);
        b.op(OP_STORE, &[var_c, next_c]);
        b.op(OP_BRANCH, &[lbl_loop_hdr]);

        // Loop merge -> return res
        b.op(OP_LABEL, &[lbl_loop_merge]);
        let final_v = b.id();
        b.op(OP_LOAD, &[t_v4, final_v, var_res]);
        b.op(OP_RETURN_VALUE, &[final_v]);
        b.op(OP_FUNCTION_END, &[]);
    }

    // =========================================================================
    // Main Vertex Shader Function
    // =========================================================================
    let lbl_main = b.id();
    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn_void]);
    b.op(OP_LABEL, &[lbl_main]);

    // Load draw_id from push constants
    let ptr_pc = b.id();
    let draw_id = b.id();
    b.op(OP_ACCESS_CHAIN, &[p_pc_u32, ptr_pc, pc_var, c_i0]);
    b.op(OP_LOAD, &[t_u32, draw_id, ptr_pc]);

    // Load per-draw metadata from VpDraws.d[draw_id]
    let ptr_vscale = b.id();
    let vscale = b.id();
    let ptr_voff = b.id();
    let voff = b.id();
    let ptr_scr = b.id();
    let scr = b.id();
    let ptr_cbase = b.id();
    let const_base = b.id();
    let ptr_minv = b.id();
    let min_vtx = b.id();
    let ptr_omask = b.id();
    let vp_out_mask = b.id();

    b.op(OP_ACCESS_CHAIN, &[p_uni_v4, ptr_vscale, var_draws, c_i0, draw_id, c_u1]);
    b.op(OP_LOAD, &[t_v4, vscale, ptr_vscale]);
    b.op(OP_ACCESS_CHAIN, &[p_uni_v4, ptr_voff, var_draws, c_i0, draw_id, c_u2]);
    b.op(OP_LOAD, &[t_v4, voff, ptr_voff]);
    b.op(OP_ACCESS_CHAIN, &[p_uni_v4, ptr_scr, var_draws, c_i0, draw_id, c_u3]);
    b.op(OP_LOAD, &[t_v4, scr, ptr_scr]);
    b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_cbase, var_draws, c_i0, draw_id, c_u4]);
    b.op(OP_LOAD, &[t_u32, const_base, ptr_cbase]);
    b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_minv, var_draws, c_i0, draw_id, c_u5]);
    b.op(OP_LOAD, &[t_u32, min_vtx, ptr_minv]);
    b.op(OP_ACCESS_CHAIN, &[p_uni_u32, ptr_omask, var_draws, c_i0, draw_id, c_u6]);
    b.op(OP_LOAD, &[t_u32, vp_out_mask, ptr_omask]);

    // rel_vtx = uint(gl_VertexIndex) - min_vtx
    let vtx_i32 = b.id();
    let vtx_u32 = b.id();
    let rel_vtx = b.id();
    b.op(OP_LOAD, &[t_i32, vtx_i32, in_vtx_idx]);
    b.op(OP_BITCAST, &[t_u32, vtx_u32, vtx_i32]);
    b.op(OP_ISUB, &[t_u32, rel_vtx, vtx_u32, min_vtx]);

    // Fetch only the input slots read by this VP (always includes 0, 3, 8)
    let mut inputs = [c_v4_0001; 16];
    inputs[3] = c_v4_one;
    let effective_mask = inputs_mask | (1 << 0) | (1 << 3) | (1 << 8);
    for slot in 0u32..16 {
        if (effective_mask & (1 << slot)) != 0 {
            let def = if slot == 3 { c_v4_one } else { c_v4_0001 };
            let val = b.id();
            let slot_id = u_consts[&slot];
            b.op(
                OP_FUNCTION_CALL,
                &[t_v4, val, fn_fetch_attr, draw_id, slot_id, rel_vtx, def],
            );
            inputs[slot as usize] = val;
        }
    }

    // Pure SSA register files for NV40 VP execution
    let mut regs = [c_v4_zero; 32];
    let _ = max_reg_plus1;
    let mut outputs = [c_v4_zero; 16];
    outputs[0] = inputs[0];
    outputs[1] = inputs[3];
    outputs[7] = inputs[8];
    let mut addr_reg = [c_i0; 4];
    let mut cc_reg = c_v4_zero;

    // Helper closure to fetch an NV40 DecodedSrc into an SSA vec4 ID
    let fetch_src = |b: &mut SpvMod,
                     src: DecodedSrc,
                     addr_val: u32,
                     regs: &[u32; 32],
                     inputs: &[u32; 16]|
     -> u32 {
        let mut val = match src.kind {
            SRC_TEMP => regs[src.idx as usize],
            SRC_INPUT => inputs[src.idx as usize],
            SRC_CONST_DIRECT => {
                let ci = u32::from(src.idx);
                if (ci as usize) < VP_MAX_CONSTS {
                    let ci_id = u_consts[&ci];
                    let c_idx = b.id();
                    let ptr = b.id();
                    let loaded = b.id();
                    b.op(OP_IADD, &[t_u32, c_idx, const_base, ci_id]);
                    b.op(OP_ACCESS_CHAIN, &[p_uni_v4, ptr, var_consts, c_i0, c_idx]);
                    b.op(OP_LOAD, &[t_v4, loaded, ptr]);
                    loaded
                } else {
                    c_v4_zero
                }
            }
            SRC_CONST_INDEXED => {
                let base_i = i_consts[&i32::from(src.idx)];
                let sum = b.id();
                let clamped_lo = b.id();
                let clamped = b.id();
                let idx_u = b.id();
                let c_idx = b.id();
                let ptr = b.id();
                let loaded = b.id();
                b.op(OP_IADD, &[t_i32, sum, base_i, addr_val]);
                b.op(OP_EXT_INST, &[t_i32, clamped_lo, glsl, GLSL_SMAX, sum, c_i0]);
                b.op(
                    OP_EXT_INST,
                    &[t_i32, clamped, glsl, GLSL_SMIN, clamped_lo, c_i_max_const],
                );
                b.op(OP_BITCAST, &[t_u32, idx_u, clamped]);
                b.op(OP_IADD, &[t_u32, c_idx, const_base, idx_u]);
                b.op(OP_ACCESS_CHAIN, &[p_uni_v4, ptr, var_consts, c_i0, c_idx]);
                b.op(OP_LOAD, &[t_v4, loaded, ptr]);
                loaded
            }
            _ => c_v4_zero,
        };
        if (src.flags & SRC_FLAG_ID_SWZ) == 0 {
            let swz = b.id();
            b.op(
                OP_VECTOR_SHUFFLE,
                &[
                    t_v4,
                    swz,
                    val,
                    val,
                    u32::from(src.swz[0]),
                    u32::from(src.swz[1]),
                    u32::from(src.swz[2]),
                    u32::from(src.swz[3]),
                ],
            );
            val = swz;
        }
        if (src.flags & SRC_FLAG_ABS) != 0 {
            let abs_v = b.id();
            b.op(OP_EXT_INST, &[t_v4, abs_v, glsl, GLSL_FABS, val]);
            val = abs_v;
        }
        if (src.flags & SRC_FLAG_NEG) != 0 {
            let neg_v = b.id();
            b.op(OP_FNEGATE, &[t_v4, neg_v, val]);
            val = neg_v;
        }
        val
    };

    let apply_mask = |b: &mut SpvMod, old_v: u32, new_v: u32, mask: u8| -> u32 {
        if mask == 0xF {
            return new_v;
        }
        if mask == 0 {
            return old_v;
        }
        let res = b.id();
        let c0 = if (mask & 8) != 0 { 4 } else { 0 };
        let c1 = if (mask & 4) != 0 { 5 } else { 1 };
        let c2 = if (mask & 2) != 0 { 6 } else { 2 };
        let c3 = if (mask & 1) != 0 { 7 } else { 3 };
        b.op(OP_VECTOR_SHUFFLE, &[t_v4, res, old_v, new_v, c0, c1, c2, c3]);
        res
    };

    let apply_mask_cond = |b: &mut SpvMod,
                           old_v: u32,
                           new_v: u32,
                           mask: u8,
                           cond_test: bool,
                           cond_op: u8,
                           cond_swz: u8,
                           cc: u32|
     -> u32 {
        if mask == 0 {
            return old_v;
        }
        if !cond_test || cond_op >= 7 {
            return apply_mask(b, old_v, new_v, mask);
        }
        if cond_op == 0 {
            return old_v;
        }
        let sx = u32::from((cond_swz >> 6) & 3);
        let sy = u32::from((cond_swz >> 4) & 3);
        let sz = u32::from((cond_swz >> 2) & 3);
        let sw = u32::from(cond_swz & 3);
        let swz_cc = if sx == 0 && sy == 1 && sz == 2 && sw == 3 {
            cc
        } else {
            let s = b.id();
            b.op(OP_VECTOR_SHUFFLE, &[t_v4, s, cc, cc, sx, sy, sz, sw]);
            s
        };
        let cmp = b.id();
        let cmp_op = match cond_op {
            1 => OP_FORD_LESS_THAN,
            2 => OP_FORD_EQUAL,
            3 => OP_FORD_LESS_THAN_EQUAL,
            4 => OP_FORD_GREATER_THAN,
            5 => OP_FUNORD_NOT_EQUAL,
            6 => OP_FORD_GREATER_THAN_EQUAL,
            _ => unreachable!(),
        };
        b.op(cmp_op, &[t_b4, cmp, swz_cc, c_v4_zero]);
        let sel = b.id();
        b.op(OP_SELECT, &[t_v4, sel, cmp, new_v, old_v]);
        apply_mask(b, old_v, sel, mask)
    };

    // Execute every decoded NV40 VP instruction
    for insn in insns {
        let addr_val = addr_reg[insn.addr_swz as usize];
        let vec_op = insn.vec_op;
        let sca_op = insn.sca_op;
        let sat = (insn.flags & INSN_FLAG_SAT) != 0;
        let cond_test = (insn.flags & INSN_FLAG_COND_TEST) != 0;
        let cond_update = (insn.flags & INSN_FLAG_COND_UPDATE) != 0;

        // Fetch operands BEFORE writing any destinations (VLIW semantics!)
        let s0 = if vec_op != 0 && vec_op <= 15 {
            fetch_src(&mut b, insn.s0, addr_val, &regs, &inputs)
        } else {
            c_v4_zero
        };
        let s1 = if matches!(vec_op, 2 | 4..=12) {
            fetch_src(&mut b, insn.s1, addr_val, &regs, &inputs)
        } else {
            c_v4_zero
        };
        let s2 = if matches!(vec_op, 3 | 4) || sca_op != 0 {
            fetch_src(&mut b, insn.s2, addr_val, &regs, &inputs)
        } else {
            c_v4_zero
        };

        // Vector unit
        let mut vec_res: Option<u32> = None;
        if vec_op != 0 && vec_op <= 15 {
            match vec_op {
                1 => vec_res = Some(s0), // MOV
                2 => {
                    let r = b.id();
                    b.op(OP_FMUL, &[t_v4, r, s0, s1]);
                    vec_res = Some(r);
                }
                3 => {
                    let r = b.id();
                    b.op(OP_FADD, &[t_v4, r, s0, s2]);
                    vec_res = Some(r);
                }
                4 => {
                    let m = b.id();
                    let r = b.id();
                    b.op(OP_FMUL, &[t_v4, m, s0, s1]);
                    b.op(OP_FADD, &[t_v4, r, m, s2]);
                    vec_res = Some(r);
                }
                5 => {
                    // DP3
                    let a0 = b.id();
                    let a1 = b.id();
                    let a2 = b.id();
                    let b0 = b.id();
                    let b1 = b.id();
                    let b2 = b.id();
                    let p0 = b.id();
                    let p1 = b.id();
                    let p2 = b.id();
                    let s01 = b.id();
                    let dot = b.id();
                    let r = b.id();
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a0, s0, 0]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a1, s0, 1]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a2, s0, 2]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b0, s1, 0]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b1, s1, 1]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b2, s1, 2]);
                    b.op(OP_FMUL, &[t_f32, p0, a0, b0]);
                    b.op(OP_FMUL, &[t_f32, p1, a1, b1]);
                    b.op(OP_FMUL, &[t_f32, p2, a2, b2]);
                    b.op(OP_FADD, &[t_f32, s01, p0, p1]);
                    b.op(OP_FADD, &[t_f32, dot, s01, p2]);
                    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, r, dot, dot, dot, dot]);
                    vec_res = Some(r);
                }
                6 => {
                    // DPH: a.x*b.x + a.y*b.y + a.z*b.z + b.w
                    let a0 = b.id();
                    let a1 = b.id();
                    let a2 = b.id();
                    let b0 = b.id();
                    let b1 = b.id();
                    let b2 = b.id();
                    let b3 = b.id();
                    let p0 = b.id();
                    let p1 = b.id();
                    let p2 = b.id();
                    let s01 = b.id();
                    let s012 = b.id();
                    let dot = b.id();
                    let r = b.id();
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a0, s0, 0]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a1, s0, 1]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a2, s0, 2]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b0, s1, 0]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b1, s1, 1]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b2, s1, 2]);
                    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, b3, s1, 3]);
                    b.op(OP_FMUL, &[t_f32, p0, a0, b0]);
                    b.op(OP_FMUL, &[t_f32, p1, a1, b1]);
                    b.op(OP_FMUL, &[t_f32, p2, a2, b2]);
                    b.op(OP_FADD, &[t_f32, s01, p0, p1]);
                    b.op(OP_FADD, &[t_f32, s012, s01, p2]);
                    b.op(OP_FADD, &[t_f32, dot, s012, b3]);
                    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, r, dot, dot, dot, dot]);
                    vec_res = Some(r);
                }
                7 => {
                    // DP4
                    let dot = b.id();
                    let r = b.id();
                    b.op(OP_DOT, &[t_f32, dot, s0, s1]);
                    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, r, dot, dot, dot, dot]);
                    vec_res = Some(r);
                }
                9 => {
                    // MIN
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_v4, r, glsl, GLSL_FMIN, s0, s1]);
                    vec_res = Some(r);
                }
                10 => {
                    // MAX
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_v4, r, glsl, GLSL_FMAX, s0, s1]);
                    vec_res = Some(r);
                }
                11 => {
                    // SLT
                    let cmp = b.id();
                    let r = b.id();
                    b.op(OP_FORD_LESS_THAN, &[t_b4, cmp, s0, s1]);
                    b.op(OP_SELECT, &[t_v4, r, cmp, c_v4_one, c_v4_zero]);
                    vec_res = Some(r);
                }
                12 => {
                    // SGE
                    let cmp = b.id();
                    let r = b.id();
                    b.op(OP_FORD_GREATER_THAN_EQUAL, &[t_b4, cmp, s0, s1]);
                    b.op(OP_SELECT, &[t_v4, r, cmp, c_v4_one, c_v4_zero]);
                    vec_res = Some(r);
                }
                13 => {
                    // ARL: addr_reg = floor(s0) as i32
                    let fl = b.id();
                    b.op(OP_EXT_INST, &[t_v4, fl, glsl, GLSL_FLOOR, s0]);
                    for lane in 0..4u32 {
                        if (insn.vec_mask & (8 >> lane)) != 0 {
                            let comp = b.id();
                            let iv = b.id();
                            b.op(OP_COMPOSITE_EXTRACT, &[t_f32, comp, fl, lane]);
                            b.op(OP_CONVERT_F_TO_S, &[t_i32, iv, comp]);
                            addr_reg[lane as usize] = iv;
                        }
                    }
                }
                14 => {
                    // FRC
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_v4, r, glsl, GLSL_FRACT, s0]);
                    vec_res = Some(r);
                }
                15 => {
                    // FLR
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_v4, r, glsl, GLSL_FLOOR, s0]);
                    vec_res = Some(r);
                }
                _ => {}
            }
        }

        // Scalar unit (uses s2.x)
        let mut sca_res: Option<u32> = None;
        if sca_op != 0 {
            let x = b.id();
            b.op(OP_COMPOSITE_EXTRACT, &[t_f32, x, s2, 0]);
            let scalar = match sca_op {
                1 => x, // MOV
                2 => {
                    // RCP
                    let r = b.id();
                    b.op(OP_FDIV, &[t_f32, r, c_f1, x]);
                    r
                }
                4 => {
                    // RSQ
                    let ax = b.id();
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_f32, ax, glsl, GLSL_FABS, x]);
                    b.op(OP_EXT_INST, &[t_f32, r, glsl, GLSL_INV_SQRT, ax]);
                    r
                }
                13 => {
                    // LG2
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_f32, r, glsl, GLSL_LOG2, x]);
                    r
                }
                14 => {
                    // EX2
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_f32, r, glsl, GLSL_EXP2, x]);
                    r
                }
                15 => {
                    // SIN
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_f32, r, glsl, GLSL_SIN, x]);
                    r
                }
                16 => {
                    // COS
                    let r = b.id();
                    b.op(OP_EXT_INST, &[t_f32, r, glsl, GLSL_COS, x]);
                    r
                }
                _ => unreachable!(),
            };
            let v = b.id();
            b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, v, scalar, scalar, scalar, scalar]);
            sca_res = Some(v);
        }

        // Write vector result
        if let Some(mut vr) = vec_res {
            if sat {
                let cl = b.id();
                b.op(OP_EXT_INST, &[t_v4, cl, glsl, GLSL_FCLAMP, vr, c_v4_zero, c_v4_one]);
                vr = cl;
            }
            if cond_update {
                cc_reg = apply_mask(&mut b, cc_reg, vr, insn.vec_mask);
            }
            if insn.vec_tmp < 32 && insn.vec_mask != 0 {
                let idx = insn.vec_tmp as usize;
                regs[idx] = apply_mask_cond(
                    &mut b,
                    regs[idx],
                    vr,
                    insn.vec_mask,
                    cond_test,
                    insn.cond_op,
                    insn.cond_swz,
                    cc_reg,
                );
            }
            if insn.dst_out < 16 && insn.vec_mask != 0 {
                let idx = insn.dst_out as usize;
                outputs[idx] = apply_mask_cond(
                    &mut b,
                    outputs[idx],
                    vr,
                    insn.vec_mask,
                    cond_test,
                    insn.cond_op,
                    insn.cond_swz,
                    cc_reg,
                );
            }
        }

        // Write scalar result
        if let Some(mut sr) = sca_res {
            if sat {
                let cl = b.id();
                b.op(OP_EXT_INST, &[t_v4, cl, glsl, GLSL_FCLAMP, sr, c_v4_zero, c_v4_one]);
                sr = cl;
            }
            if cond_update && vec_op == 0 {
                cc_reg = apply_mask(&mut b, cc_reg, sr, insn.sca_mask);
            }
            if insn.sca_tmp < 32 && insn.sca_mask != 0 {
                let idx = insn.sca_tmp as usize;
                regs[idx] = apply_mask_cond(
                    &mut b,
                    regs[idx],
                    sr,
                    insn.sca_mask,
                    cond_test,
                    insn.cond_op,
                    insn.cond_swz,
                    cc_reg,
                );
            }
            if insn.dst_out < 16 && vec_op == 0 && insn.sca_mask != 0 {
                let idx = insn.dst_out as usize;
                outputs[idx] = apply_mask_cond(
                    &mut b,
                    outputs[idx],
                    sr,
                    insn.sca_mask,
                    cond_test,
                    insn.cond_op,
                    insn.cond_swz,
                    cc_reg,
                );
            }
        }
    }

    // Viewport transform: exact parity with CPU `transform_vertex_with_vp` + `build_rsx_hw_vert_spv`
    let pos = outputs[0];
    let px_raw = b.id();
    let py_raw = b.id();
    let pz_raw = b.id();
    let pw = b.id();
    let abs_w = b.id();
    let w_ok = b.id();
    let rcp_w = b.id();
    let inv_w = b.id();
    let ndc_x = b.id();
    let ndc_y = b.id();
    let ndc_z = b.id();
    let vsx = b.id();
    let vsy = b.id();
    let vsz = b.id();
    let vox = b.id();
    let voy = b.id();
    let voz = b.id();
    let sx0 = b.id();
    let sy0 = b.id();
    let sz0 = b.id();
    let screen_x = b.id();
    let screen_y = b.id();
    let depth_raw = b.id();
    let depth_clamped = b.id();
    let fb_w = b.id();
    let fb_h = b.id();
    let nx0 = b.id();
    let nx1 = b.id();
    let clip_x = b.id();
    let ny0 = b.id();
    let ny1 = b.id();
    let clip_y = b.id();
    let w_pos = b.id();
    let clip_z = b.id();
    let final_pos = b.id();

    // True 4D homogeneous clip-space transform (exact viewport parity with RSX + proper hardware
    // frustum/near-plane clipping and perspective-correct interpolation):
    //   clip_x = (px * vsx + pw * vox) / fb_w * 2.0 - pw
    //   clip_y = (py * vsy + pw * voy) / fb_h * 2.0 - pw
    //   clip_z = pz * vsz + pw * voz
    //   clip_w = pw
    // For any vertex with pw > 0, (clip_x/pw, clip_y/pw, clip_z/pw) is identical to the
    // perspective-divided RSX viewport coordinates, while triangles straddling pw=0 or z=0
    // are clipped cleanly in 4D homogeneous space by Vulkan instead of inverting/exploding.
    let _ = (rcp_w, inv_w, ndc_x, ndc_y, ndc_z, depth_clamped, w_pos);
    let pw_safe = b.id();
    let ox_w = b.id();
    let oy_w = b.id();
    let oz_w = b.id();
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, px_raw, pos, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, py_raw, pos, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, pz_raw, pos, 2]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, pw, pos, 3]);
    b.op(OP_EXT_INST, &[t_f32, abs_w, glsl, GLSL_FABS, pw]);
    b.op(OP_FORD_GREATER_THAN, &[t_bool, w_ok, abs_w, c_feps]);
    b.op(OP_SELECT, &[t_f32, pw_safe, w_ok, pw, c_f1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, vsx, vscale, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, vsy, vscale, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, vsz, vscale, 2]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, vox, voff, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, voy, voff, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, voz, voff, 2]);
    b.op(OP_FMUL, &[t_f32, sx0, px_raw, vsx]);
    b.op(OP_FMUL, &[t_f32, ox_w, pw_safe, vox]);
    b.op(OP_FADD, &[t_f32, screen_x, sx0, ox_w]);
    b.op(OP_FMUL, &[t_f32, sy0, py_raw, vsy]);
    b.op(OP_FMUL, &[t_f32, oy_w, pw_safe, voy]);
    b.op(OP_FADD, &[t_f32, screen_y, sy0, oy_w]);
    b.op(OP_FMUL, &[t_f32, sz0, pz_raw, vsz]);
    b.op(OP_FMUL, &[t_f32, oz_w, pw_safe, voz]);
    b.op(OP_FADD, &[t_f32, depth_raw, sz0, oz_w]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, fb_w, scr, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, fb_h, scr, 1]);
    b.op(OP_FDIV, &[t_f32, nx0, screen_x, fb_w]);
    b.op(OP_FMUL, &[t_f32, nx1, nx0, c_f2]);
    b.op(OP_FSUB, &[t_f32, clip_x, nx1, pw_safe]);
    b.op(OP_FDIV, &[t_f32, ny0, screen_y, fb_h]);
    b.op(OP_FMUL, &[t_f32, ny1, ny0, c_f2]);
    b.op(OP_FSUB, &[t_f32, clip_y, ny1, pw_safe]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, final_pos, clip_x, clip_y, depth_raw, pw_safe]);
    let _ = clip_z;
    b.op(OP_STORE, &[out_pos, final_pos]);

    // UVs: outputs[7].xy and outputs[7].zw
    let o7 = outputs[7];
    let uv = b.id();
    let uv2 = b.id();
    b.op(OP_VECTOR_SHUFFLE, &[t_v2, uv, o7, o7, 0, 1]);
    b.op(OP_VECTOR_SHUFFLE, &[t_v2, uv2, o7, o7, 2, 3]);
    b.op(OP_STORE, &[out_uv, uv]);
    b.op(OP_STORE, &[out_uv2, uv2]);

    // Color: if outputs[1] == vec4(0) && (vp_output_mask & 1) == 0 -> vec4(1.0), else clamp(outputs[1], 0, 1)
    let raw_col = outputs[1];
    let col_eq0_v = b.id();
    let col_eq0 = b.id();
    let omask_bit0 = b.id();
    let omask_zero = b.id();
    let force_white = b.id();
    let clamped_col = b.id();
    let final_col = b.id();

    b.op(OP_FORD_EQUAL, &[t_b4, col_eq0_v, raw_col, c_v4_zero]);
    b.op(OP_ALL, &[t_bool, col_eq0, col_eq0_v]);
    b.op(OP_BITWISE_AND, &[t_u32, omask_bit0, vp_out_mask, c_u1]);
    b.op(OP_IEQUAL, &[t_bool, omask_zero, omask_bit0, c_u0]);
    b.op(OP_LOGICAL_AND, &[t_bool, force_white, col_eq0, omask_zero]);
    b.op(OP_EXT_INST, &[t_v4, clamped_col, glsl, GLSL_FCLAMP, raw_col, c_v4_zero, c_v4_one]);
    b.op(OP_SELECT, &[t_v4, final_col, force_white, c_v4_one, clamped_col]);
    b.op(OP_STORE, &[out_col, final_col]);

    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    Some(b.finish())
}

#[cfg(test)]
mod tests {
    use crate::spirv::validate_spv_structure;
    use crate::vp::{DecodedVp, VP_MAX_INSNS};

    #[test]
    fn test_nv40_vp_spirv_compiles_and_validates() {
        // Simple NV40 VP: MOV o[0], v[0]; MOV o[1], v[3]; MOV o[7], v[8] (end)
        let mut prog = [[0u32; 4]; VP_MAX_INSNS];
        // MOV o[0], v[0]: vec_op=1, input_src=0, src0=input(2) + id_swz (0,1,2,3 -> 0x1B<<8 = 0x1B00 -> bits), dst_out=0, vec_mask=0xF, end=1
        let src0_id = 2u32 | (0 << 14) | (1 << 12) | (2 << 10) | (3 << 8);
        prog[0][0] = 0x3F << 15; // vec_tmp = 63 (none)
        prog[0][1] = (1 << 22) | (0 << 8) | ((src0_id >> 9) & 0xFF);
        prog[0][2] = (src0_id & 0x1FF) << 23;
        prog[0][3] = (0 << 2) | (0x3F << 7) | (0xF << 13) | 1;

        let decoded = DecodedVp::decode(&prog, 0);
        let spv = decoded.spirv().expect("SPIR-V compilation should succeed");
        validate_spv_structure(spv).expect("generated SPIR-V structure must be valid");
    }
}
