//! Pure-Rust SPIR-V 1.0 binary assembler for Phase 2 Vulkan presentation & egui overlay shaders.

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_0: u32 = 0x0001_0000;

// SPIR-V Opcodes
const OP_CAPABILITY: u16 = 17;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_TYPE_FLOAT: u16 = 22;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_IMAGE: u16 = 25;
const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_CONSTANT: u16 = 43;
const OP_VARIABLE: u16 = 59;
const OP_FUNCTION: u16 = 54;
const OP_LABEL: u16 = 248;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
const OP_FMUL: u16 = 133;
const OP_FDIV: u16 = 136;
const OP_FSUB: u16 = 131;
const OP_RETURN: u16 = 253;
const OP_FUNCTION_END: u16 = 56;

// Storage Classes
const SC_UNIFORM_CONSTANT: u32 = 0;
const SC_INPUT: u32 = 1;
const SC_OUTPUT: u32 = 3;
const SC_PUSH_CONSTANT: u32 = 9;

// Decorations
const DEC_BLOCK: u32 = 2;
const DEC_BUILTIN: u32 = 11;
const DEC_LOCATION: u32 = 30;
const DEC_BINDING: u32 = 33;
const DEC_DESCRIPTOR_SET: u32 = 34;
const DEC_OFFSET: u32 = 35;

// BuiltIns
const BUILTIN_POSITION: u32 = 0;

// Execution Models / Modes
const MODEL_VERTEX: u32 = 0;
const MODEL_FRAGMENT: u32 = 4;
const MODE_ORIGIN_UPPER_LEFT: u32 = 7;

struct SpvBuilder {
    words: Vec<u32>,
    next_id: u32,
}

impl SpvBuilder {
    fn new() -> Self {
        Self {
            words: vec![SPIRV_MAGIC, SPIRV_VERSION_1_0, 0, 0, 0],
            next_id: 1,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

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

/// Validates basic SPIR-V binary structure (magic, header, exact instruction word counts).
pub fn validate_spv_structure(words: &[u32]) -> Result<(), &'static str> {
    if words.len() < 5 {
        return Err("SPIR-V too short");
    }
    if words[0] != SPIRV_MAGIC {
        return Err("invalid SPIR-V magic");
    }
    if words[3] == 0 {
        return Err("invalid SPIR-V ID bound");
    }
    let mut idx = 5;
    while idx < words.len() {
        let wc = (words[idx] >> 16) as usize;
        if wc == 0 || idx + wc > words.len() {
            return Err("invalid SPIR-V instruction word count");
        }
        idx += wc;
    }
    Ok(())
}

/// Fullscreen textured quad vertex shader:
/// `in vec2 pos (loc 0)`, `in vec2 uv (loc 1)` -> `gl_Position = vec4(pos, 0, 1)`, `out vec2 uv (loc 0)`.
pub fn build_blit_vert_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_pos = b.id();
    let in_uv = b.id();
    let out_pos = b.id();
    let out_uv = b.id();

    b.op(OP_CAPABILITY, &[1]); // Shader
    b.op(OP_MEMORY_MODEL, &[0, 1]); // Logical, GLSL450
    b.entry_point(MODEL_VERTEX, main_fn, "main", &[in_pos, in_uv, out_pos, out_uv]);

    b.op(OP_DECORATE, &[in_pos, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let p_in_v2 = b.id();
    let p_out_v2 = b.id();
    let p_out_v4 = b.id();
    let c_zero = b.id();
    let c_one = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v2, SC_OUTPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_CONSTANT, &[t_f32, c_zero, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_one, 1.0f32.to_bits()]);

    b.op(OP_VARIABLE, &[p_in_v2, in_pos, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_pos, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv, SC_OUTPUT]);

    let lbl = b.id();
    let pos_val = b.id();
    let px = b.id();
    let py = b.id();
    let pos4 = b.id();
    let uv_val = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_LOAD, &[t_v2, pos_val, in_pos]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, px, pos_val, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, py, pos_val, 1]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, pos4, px, py, c_zero, c_one]);
    b.op(OP_STORE, &[out_pos, pos4]);
    b.op(OP_LOAD, &[t_v2, uv_val, in_uv]);
    b.op(OP_STORE, &[out_uv, uv_val]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Textured quad fragment shader:
/// `in vec2 uv (loc 0)`, `sampler2D tex (set 0, binding 0)` -> `out vec4 color (loc 0)`.
pub fn build_blit_frag_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_uv = b.id();
    let out_col = b.id();
    let tex_var = b.id();

    b.op(OP_CAPABILITY, &[1]);
    b.op(OP_MEMORY_MODEL, &[0, 1]);
    b.entry_point(MODEL_FRAGMENT, main_fn, "main", &[in_uv, out_col]);
    b.op(OP_EXECUTION_MODE, &[main_fn, MODE_ORIGIN_UPPER_LEFT]);

    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[tex_var, DEC_DESCRIPTOR_SET, 0]);
    b.op(OP_DECORATE, &[tex_var, DEC_BINDING, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let t_img = b.id();
    let t_samp_img = b.id();
    let p_in_v2 = b.id();
    let p_out_v4 = b.id();
    let p_uc_samp = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    // OpTypeImage: f32, Dim=2D(1), Depth=0, Arrayed=0, MS=0, Sampled=1, Format=Unknown(0)
    b.op(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    b.op(OP_TYPE_SAMPLED_IMAGE, &[t_samp_img, t_img]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_uc_samp, SC_UNIFORM_CONSTANT, t_samp_img]);

    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_uc_samp, tex_var, SC_UNIFORM_CONSTANT]);

    let lbl = b.id();
    let samp_val = b.id();
    let uv_val = b.id();
    let sampled = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_LOAD, &[t_samp_img, samp_val, tex_var]);
    b.op(OP_LOAD, &[t_v2, uv_val, in_uv]);
    b.op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[t_v4, sampled, samp_val, uv_val]);
    b.op(OP_STORE, &[out_col, sampled]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Egui 2D overlay vertex shader:
/// PushConstant `{ vec2 screen_size }`, `in vec2 pos (0)`, `in vec2 uv (1)`, `in vec4 col (2)`.
pub fn build_egui_vert_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_pos = b.id();
    let in_uv = b.id();
    let in_col = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let out_col = b.id();
    let pc_struct = b.id();
    let pc_var = b.id();

    b.op(OP_CAPABILITY, &[1]);
    b.op(OP_MEMORY_MODEL, &[0, 1]);
    b.entry_point(
        MODEL_VERTEX,
        main_fn,
        "main",
        &[in_pos, in_uv, in_col, out_pos, out_uv, out_col],
    );

    b.op(OP_DECORATE, &[in_pos, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 2]);
    b.op(OP_DECORATE, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[pc_struct, 0, DEC_OFFSET, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_i32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let p_in_v2 = b.id();
    let p_in_v4 = b.id();
    let p_out_v2 = b.id();
    let p_out_v4 = b.id();
    let p_pc_struct = b.id();
    let p_pc_v2 = b.id();
    let c_i0 = b.id();
    let c_0 = b.id();
    let c_1 = b.id();
    let c_2 = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    b.op(OP_TYPE_STRUCT, &[pc_struct, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_out_v2, SC_OUTPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_pc_struct, SC_PUSH_CONSTANT, pc_struct]);
    b.op(OP_TYPE_POINTER, &[p_pc_v2, SC_PUSH_CONSTANT, t_v2]);
    b.op(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.op(OP_CONSTANT, &[t_f32, c_0, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_1, 1.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_2, 2.0f32.to_bits()]);

    b.op(OP_VARIABLE, &[p_in_v2, in_pos, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v4, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_pos, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_pc_struct, pc_var, SC_PUSH_CONSTANT]);

    let lbl = b.id();
    let pc_ptr = b.id();
    let scr = b.id();
    let pos = b.id();
    let uv = b.id();
    let col = b.id();
    let px = b.id();
    let py = b.id();
    let sx = b.id();
    let sy = b.id();
    let nx0 = b.id();
    let nx1 = b.id();
    let nx = b.id();
    let ny0 = b.id();
    let ny1 = b.id();
    let ny = b.id();
    let out4 = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_ACCESS_CHAIN, &[p_pc_v2, pc_ptr, pc_var, c_i0]);
    b.op(OP_LOAD, &[t_v2, scr, pc_ptr]);
    b.op(OP_LOAD, &[t_v2, pos, in_pos]);
    b.op(OP_LOAD, &[t_v2, uv, in_uv]);
    b.op(OP_LOAD, &[t_v4, col, in_col]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, px, pos, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, py, pos, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, sx, scr, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, sy, scr, 1]);
    b.op(OP_FDIV, &[t_f32, nx0, px, sx]);
    b.op(OP_FMUL, &[t_f32, nx1, nx0, c_2]);
    b.op(OP_FSUB, &[t_f32, nx, nx1, c_1]);
    b.op(OP_FDIV, &[t_f32, ny0, py, sy]);
    b.op(OP_FMUL, &[t_f32, ny1, ny0, c_2]);
    b.op(OP_FSUB, &[t_f32, ny, ny1, c_1]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, out4, nx, ny, c_0, c_1]);
    b.op(OP_STORE, &[out_pos, out4]);
    b.op(OP_STORE, &[out_uv, uv]);
    b.op(OP_STORE, &[out_col, col]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Egui 2D overlay fragment shader: `out_color = texture(font_tex, uv) * in_color`.
pub fn build_egui_frag_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_uv = b.id();
    let in_col = b.id();
    let out_col = b.id();
    let tex_var = b.id();

    b.op(OP_CAPABILITY, &[1]);
    b.op(OP_MEMORY_MODEL, &[0, 1]);
    b.entry_point(MODEL_FRAGMENT, main_fn, "main", &[in_uv, in_col, out_col]);
    b.op(OP_EXECUTION_MODE, &[main_fn, MODE_ORIGIN_UPPER_LEFT]);

    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[tex_var, DEC_DESCRIPTOR_SET, 0]);
    b.op(OP_DECORATE, &[tex_var, DEC_BINDING, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let t_img = b.id();
    let t_samp_img = b.id();
    let p_in_v2 = b.id();
    let p_in_v4 = b.id();
    let p_out_v4 = b.id();
    let p_uc_samp = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    b.op(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    b.op(OP_TYPE_SAMPLED_IMAGE, &[t_samp_img, t_img]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_uc_samp, SC_UNIFORM_CONSTANT, t_samp_img]);

    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v4, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_uc_samp, tex_var, SC_UNIFORM_CONSTANT]);

    let lbl = b.id();
    let samp_val = b.id();
    let uv_val = b.id();
    let col_val = b.id();
    let sampled = b.id();
    let final_col = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_LOAD, &[t_samp_img, samp_val, tex_var]);
    b.op(OP_LOAD, &[t_v2, uv_val, in_uv]);
    b.op(OP_LOAD, &[t_v4, col_val, in_col]);
    b.op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[t_v4, sampled, samp_val, uv_val]);
    b.op(OP_FMUL, &[t_v4, final_col, sampled, col_val]);
    b.op(OP_STORE, &[out_col, final_col]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Hardware RSX 2D/2.5D vertex shader:
/// PushConstant `{ vec2 screen_size }`,
/// `in vec2 pos (0)`, `in vec2 uv (1)`, `in vec2 uv2 (2)`, `in vec4 col (3)`.
pub fn build_rsx_hw_vert_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_pos = b.id();
    let in_uv = b.id();
    let in_uv2 = b.id();
    let in_col = b.id();
    let out_pos = b.id();
    let out_uv = b.id();
    let out_uv2 = b.id();
    let out_col = b.id();
    let pc_struct = b.id();
    let pc_var = b.id();

    b.op(OP_CAPABILITY, &[1]);
    b.op(OP_MEMORY_MODEL, &[0, 1]);
    b.entry_point(
        MODEL_VERTEX,
        main_fn,
        "main",
        &[in_pos, in_uv, in_uv2, in_col, out_pos, out_uv, out_uv2, out_col],
    );

    b.op(OP_DECORATE, &[in_pos, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[in_uv2, DEC_LOCATION, 2]);
    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 3]);
    b.op(OP_DECORATE, &[out_pos, DEC_BUILTIN, BUILTIN_POSITION]);
    b.op(OP_DECORATE, &[out_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[out_uv2, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 2]);
    b.op(OP_DECORATE, &[pc_struct, DEC_BLOCK]);
    b.op(OP_MEMBER_DECORATE, &[pc_struct, 0, DEC_OFFSET, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_i32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let p_in_v2 = b.id();
    let p_in_v4 = b.id();
    let p_out_v2 = b.id();
    let p_out_v4 = b.id();
    let p_pc_struct = b.id();
    let p_pc_v2 = b.id();
    let c_i0 = b.id();
    let c_0 = b.id();
    let c_1 = b.id();
    let c_2 = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_INT, &[t_i32, 32, 1]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    b.op(OP_TYPE_STRUCT, &[pc_struct, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_out_v2, SC_OUTPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_pc_struct, SC_PUSH_CONSTANT, pc_struct]);
    b.op(OP_TYPE_POINTER, &[p_pc_v2, SC_PUSH_CONSTANT, t_v2]);
    b.op(OP_CONSTANT, &[t_i32, c_i0, 0]);
    b.op(OP_CONSTANT, &[t_f32, c_0, 0.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_1, 1.0f32.to_bits()]);
    b.op(OP_CONSTANT, &[t_f32, c_2, 2.0f32.to_bits()]);

    b.op(OP_VARIABLE, &[p_in_v2, in_pos, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v2, in_uv2, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v4, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_pos, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v2, out_uv2, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_pc_struct, pc_var, SC_PUSH_CONSTANT]);

    let lbl = b.id();
    let pc_ptr = b.id();
    let scr = b.id();
    let pos = b.id();
    let uv = b.id();
    let uv2 = b.id();
    let col = b.id();
    let px = b.id();
    let py = b.id();
    let sx = b.id();
    let sy = b.id();
    let nx0 = b.id();
    let nx1 = b.id();
    let nx = b.id();
    let ny0 = b.id();
    let ny1 = b.id();
    let ny = b.id();
    let out4 = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_ACCESS_CHAIN, &[p_pc_v2, pc_ptr, pc_var, c_i0]);
    b.op(OP_LOAD, &[t_v2, scr, pc_ptr]);
    b.op(OP_LOAD, &[t_v2, pos, in_pos]);
    b.op(OP_LOAD, &[t_v2, uv, in_uv]);
    b.op(OP_LOAD, &[t_v2, uv2, in_uv2]);
    b.op(OP_LOAD, &[t_v4, col, in_col]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, px, pos, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, py, pos, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, sx, scr, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, sy, scr, 1]);
    b.op(OP_FDIV, &[t_f32, nx0, px, sx]);
    b.op(OP_FMUL, &[t_f32, nx1, nx0, c_2]);
    b.op(OP_FSUB, &[t_f32, nx, nx1, c_1]);
    b.op(OP_FDIV, &[t_f32, ny0, py, sy]);
    b.op(OP_FMUL, &[t_f32, ny1, ny0, c_2]);
    b.op(OP_FSUB, &[t_f32, ny, ny1, c_1]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, out4, nx, ny, c_0, c_1]);
    b.op(OP_STORE, &[out_pos, out4]);
    b.op(OP_STORE, &[out_uv, uv]);
    b.op(OP_STORE, &[out_uv2, uv2]);
    b.op(OP_STORE, &[out_col, col]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}

/// Hardware RSX fragment shader with optional alpha mask texture on descriptor set 1:
/// `out_color = vec4(t0.rgb, t0.a * t_mask.a) * in_color`.
pub fn build_rsx_hw_frag_spv() -> Vec<u32> {
    let mut b = SpvBuilder::new();
    let main_fn = b.id();
    let in_uv = b.id();
    let in_uv2 = b.id();
    let in_col = b.id();
    let out_col = b.id();
    let tex0_var = b.id();
    let tex1_var = b.id();

    b.op(OP_CAPABILITY, &[1]);
    b.op(OP_MEMORY_MODEL, &[0, 1]);
    b.entry_point(MODEL_FRAGMENT, main_fn, "main", &[in_uv, in_uv2, in_col, out_col]);
    b.op(OP_EXECUTION_MODE, &[main_fn, MODE_ORIGIN_UPPER_LEFT]);

    b.op(OP_DECORATE, &[in_uv, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[in_uv2, DEC_LOCATION, 1]);
    b.op(OP_DECORATE, &[in_col, DEC_LOCATION, 2]);
    b.op(OP_DECORATE, &[out_col, DEC_LOCATION, 0]);
    b.op(OP_DECORATE, &[tex0_var, DEC_DESCRIPTOR_SET, 0]);
    b.op(OP_DECORATE, &[tex0_var, DEC_BINDING, 0]);
    b.op(OP_DECORATE, &[tex1_var, DEC_DESCRIPTOR_SET, 1]);
    b.op(OP_DECORATE, &[tex1_var, DEC_BINDING, 0]);

    let t_void = b.id();
    let t_fn = b.id();
    let t_f32 = b.id();
    let t_v2 = b.id();
    let t_v4 = b.id();
    let t_img = b.id();
    let t_samp_img = b.id();
    let p_in_v2 = b.id();
    let p_in_v4 = b.id();
    let p_out_v4 = b.id();
    let p_uc_samp = b.id();

    b.op(OP_TYPE_VOID, &[t_void]);
    b.op(OP_TYPE_FUNCTION, &[t_fn, t_void]);
    b.op(OP_TYPE_FLOAT, &[t_f32, 32]);
    b.op(OP_TYPE_VECTOR, &[t_v2, t_f32, 2]);
    b.op(OP_TYPE_VECTOR, &[t_v4, t_f32, 4]);
    b.op(OP_TYPE_IMAGE, &[t_img, t_f32, 1, 0, 0, 0, 1, 0]);
    b.op(OP_TYPE_SAMPLED_IMAGE, &[t_samp_img, t_img]);
    b.op(OP_TYPE_POINTER, &[p_in_v2, SC_INPUT, t_v2]);
    b.op(OP_TYPE_POINTER, &[p_in_v4, SC_INPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_out_v4, SC_OUTPUT, t_v4]);
    b.op(OP_TYPE_POINTER, &[p_uc_samp, SC_UNIFORM_CONSTANT, t_samp_img]);

    b.op(OP_VARIABLE, &[p_in_v2, in_uv, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v2, in_uv2, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_in_v4, in_col, SC_INPUT]);
    b.op(OP_VARIABLE, &[p_out_v4, out_col, SC_OUTPUT]);
    b.op(OP_VARIABLE, &[p_uc_samp, tex0_var, SC_UNIFORM_CONSTANT]);
    b.op(OP_VARIABLE, &[p_uc_samp, tex1_var, SC_UNIFORM_CONSTANT]);

    let lbl = b.id();
    let samp0 = b.id();
    let samp1 = b.id();
    let uv_val = b.id();
    let uv2_val = b.id();
    let col_val = b.id();
    let t0 = b.id();
    let tm = b.id();
    let r = b.id();
    let g = b.id();
    let bl = b.id();
    let a0 = b.id();
    let am = b.id();
    let a_mul = b.id();
    let comb = b.id();
    let final_col = b.id();

    b.op(OP_FUNCTION, &[t_void, main_fn, 0, t_fn]);
    b.op(OP_LABEL, &[lbl]);
    b.op(OP_LOAD, &[t_samp_img, samp0, tex0_var]);
    b.op(OP_LOAD, &[t_samp_img, samp1, tex1_var]);
    b.op(OP_LOAD, &[t_v2, uv_val, in_uv]);
    b.op(OP_LOAD, &[t_v2, uv2_val, in_uv2]);
    b.op(OP_LOAD, &[t_v4, col_val, in_col]);
    b.op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[t_v4, t0, samp0, uv_val]);
    b.op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[t_v4, tm, samp1, uv2_val]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, r, t0, 0]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, g, t0, 1]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, bl, t0, 2]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, a0, t0, 3]);
    b.op(OP_COMPOSITE_EXTRACT, &[t_f32, am, tm, 3]);
    b.op(OP_FMUL, &[t_f32, a_mul, a0, am]);
    b.op(OP_COMPOSITE_CONSTRUCT, &[t_v4, comb, r, g, bl, a_mul]);
    b.op(OP_FMUL, &[t_v4, final_col, comb, col_val]);
    b.op(OP_STORE, &[out_col, final_col]);
    b.op(OP_RETURN, &[]);
    b.op(OP_FUNCTION_END, &[]);
    b.finish()
}
