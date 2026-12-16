//! NV40 RSX command FIFO decoder and 2D surface operations.

use cellforge_memory::MemoryBus;

use crate::{RsxEngine, RSX_CTRL_ADDR, RSX_LABELS_ADDR, RSX_VRAM_BASE};

// NV406E / NV4097 method registers (byte offsets)
pub const NV406E_SET_REFERENCE: u32 = 0x0050;
pub const NV406E_SEMAPHORE_OFFSET: u32 = 0x0064;
pub const NV406E_SEMAPHORE_RELEASE: u32 = 0x006C;
pub const NV4097_SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0200;
pub const NV4097_SET_SURFACE_CLIP_VERTICAL: u32 = 0x0204;
pub const NV4097_SET_SURFACE_COLOR_APITCH: u32 = 0x020C;
pub const NV4097_SET_SURFACE_COLOR_AOFFSET: u32 = 0x0210;
pub const NV4097_SET_BLEND_ENABLE: u32 = 0x0310;
pub const NV4097_SET_BLEND_FUNC_SFACTOR: u32 = 0x0314;
pub const NV4097_SET_BLEND_FUNC_DFACTOR: u32 = 0x0318;
pub const NV4097_SET_SCISSOR_HORIZONTAL: u32 = 0x08C0;
pub const NV4097_SET_SCISSOR_VERTICAL: u32 = 0x08C4;
pub const NV4097_SET_VIEWPORT_OFFSET: u32 = 0x0A20;
pub const NV4097_SET_VIEWPORT_SCALE: u32 = 0x0A30;
pub const NV4097_SET_TRANSFORM_PROGRAM: u32 = 0x0B80;
pub const NV4097_SET_VERTEX_DATA_ARRAY_OFFSET: u32 = 0x1680;
pub const NV4097_SET_VERTEX_DATA_ARRAY_FORMAT: u32 = 0x1740;
pub const NV4097_SET_BEGIN_END: u32 = 0x1808;
pub const NV4097_DRAW_ARRAYS: u32 = 0x1814;
pub const NV4097_INLINE_ARRAY: u32 = 0x1818;
pub const NV4097_SET_INDEX_ARRAY_ADDRESS: u32 = 0x181C;
pub const NV4097_SET_INDEX_ARRAY_DMA: u32 = 0x1820;
pub const NV4097_DRAW_INDEX_ARRAY: u32 = 0x1824;
pub const NV4097_SET_TEXTURE_CONTROL3: u32 = 0x1840;
pub const NV4097_SET_TEXTURE_OFFSET: u32 = 0x1A00;
pub const NV4097_SET_TEXTURE_FORMAT: u32 = 0x1A04;
pub const NV4097_SET_TEXTURE_CONTROL0: u32 = 0x1A0C;
pub const NV4097_SET_TEXTURE_IMAGE_RECT: u32 = 0x1A18;
pub const NV4097_SET_VERTEX_DATA4F_M: u32 = 0x1C00;
pub const NV4097_SET_SEMAPHORE_OFFSET: u32 = 0x1D6C;
pub const NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE: u32 = 0x1D70;
pub const NV4097_TEXTURE_READ_SEMAPHORE_RELEASE: u32 = 0x1D74;
pub const NV4097_SET_COLOR_CLEAR_VALUE: u32 = 0x1D90;
pub const NV4097_CLEAR_SURFACE: u32 = 0x1D94;
pub const NV4097_SET_TRANSFORM_PROGRAM_LOAD: u32 = 0x1E9C;
pub const NV4097_SET_TRANSFORM_PROGRAM_START: u32 = 0x1EA0;
pub const NV4097_SET_TRANSFORM_CONSTANT_LOAD: u32 = 0x1EFC;
pub const NV4097_SET_TRANSFORM_CONSTANT: u32 = 0x1F00;

// FIFO packet flags
const CELL_GCM_METHOD_FLAG_NON_INCREMENT: u32 = 0x4000_0000;
const CELL_GCM_METHOD_FLAG_JUMP: u32 = 0x2000_0000;
const CELL_GCM_METHOD_FLAG_CALL: u32 = 0x0000_0002;
const CELL_GCM_METHOD_FLAG_RETURN: u32 = 0x0002_0000;

/// Processes NV40 commands from `get` up to `put` (or `max_cmds`), returning the new `get` address.
pub fn process_fifo(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mut get: u32,
    put: u32,
    max_cmds: usize,
) -> u32 {
    let mut executed = 0usize;
    let mut call_stack: Vec<u32> = Vec::new();

    while get != put && executed < max_cmds {
        let Ok(cmd) = mem.read_u32(get) else {
            break;
        };
        get = get.wrapping_add(4);
        executed += 1;

        let base = if rsx.io_base != 0 {
            rsx.io_base
        } else {
            RSX_VRAM_BASE
        };
        if (cmd & CELL_GCM_METHOD_FLAG_JUMP) != 0 {
            let target = cmd & 0x1FFF_FFFC;
            get = base.wrapping_add(target);
            continue;
        }
        if (cmd & CELL_GCM_METHOD_FLAG_CALL) != 0 {
            if call_stack.len() < 16 {
                call_stack.push(get);
                let target = cmd & 0xFFFF_FFFC;
                get = base.wrapping_add(target);
            }
            continue;
        }
        if (cmd & CELL_GCM_METHOD_FLAG_RETURN) != 0 {
            if let Some(ret) = call_stack.pop() {
                get = ret;
            } else {
                break;
            }
            continue;
        }

        let non_inc = (cmd & CELL_GCM_METHOD_FLAG_NON_INCREMENT) != 0;
        let count = ((cmd >> 18) & 0x7FF) as usize;
        let mut method = cmd & 0x0003_FFFC;

        for _ in 0..count {
            if get == put || executed >= max_cmds {
                rsx.stats.fifo_commands += executed as u64;
                return get;
            }
            let Ok(arg) = mem.read_u32(get) else {
                rsx.stats.fifo_commands += executed as u64;
                return get;
            };
            get = get.wrapping_add(4);
            executed += 1;
            execute_method(rsx, mem, method, arg);
            if !non_inc {
                method = method.wrapping_add(4);
            }
        }
    }
    rsx.stats.fifo_commands += executed as u64;
    get
}

fn execute_method(rsx: &mut RsxEngine, mem: &MemoryBus, method: u32, arg: u32) {
    *rsx.method_counts.entry(method).or_insert(0) += 1;
    match method {
        NV406E_SET_REFERENCE => {
            let _ = mem.write_u32(RSX_CTRL_ADDR + 8, arg);
        }
        NV406E_SEMAPHORE_OFFSET | NV4097_SET_SEMAPHORE_OFFSET => {
            rsx.semaphore_offset = arg & 0xFFF;
        }
        NV406E_SEMAPHORE_RELEASE | NV4097_TEXTURE_READ_SEMAPHORE_RELEASE => {
            let addr = RSX_LABELS_ADDR.wrapping_add(rsx.semaphore_offset);
            let _ = mem.write_u32(addr, arg);
        }
        NV4097_SET_SURFACE_CLIP_HORIZONTAL => {
            rsx.surface_clip_x = arg & 0xFFFF;
            rsx.surface_clip_w = (arg >> 16) & 0xFFFF;
        }
        NV4097_SET_SURFACE_CLIP_VERTICAL => {
            rsx.surface_clip_y = arg & 0xFFFF;
            rsx.surface_clip_h = (arg >> 16) & 0xFFFF;
        }
        NV4097_SET_SURFACE_COLOR_AOFFSET => {
            rsx.surface_color_offset = arg;
        }
        NV4097_SET_SURFACE_COLOR_APITCH => {
            rsx.surface_color_pitch = arg;
        }
        NV4097_SET_BLEND_ENABLE => {
            rsx.blend.enabled = arg != 0;
        }
        NV4097_SET_BLEND_FUNC_SFACTOR => {
            rsx.blend.sfactor = arg;
        }
        NV4097_SET_BLEND_FUNC_DFACTOR => {
            rsx.blend.dfactor = arg;
        }
        NV4097_SET_SCISSOR_HORIZONTAL => {
            rsx.scissor.enabled = true;
            rsx.scissor.x = arg & 0xFFFF;
            rsx.scissor.w = (arg >> 16) & 0xFFFF;
        }
        NV4097_SET_SCISSOR_VERTICAL => {
            rsx.scissor.enabled = true;
            rsx.scissor.y = arg & 0xFFFF;
            rsx.scissor.h = (arg >> 16) & 0xFFFF;
        }
        m if (NV4097_SET_VIEWPORT_OFFSET..NV4097_SET_VIEWPORT_OFFSET + 16).contains(&m) => {
            let idx = ((m - NV4097_SET_VIEWPORT_OFFSET) / 4) as usize;
            rsx.viewport_offset[idx] = f32::from_bits(arg);
        }
        m if (NV4097_SET_VIEWPORT_SCALE..NV4097_SET_VIEWPORT_SCALE + 16).contains(&m) => {
            let idx = ((m - NV4097_SET_VIEWPORT_SCALE) / 4) as usize;
            rsx.viewport_scale[idx] = f32::from_bits(arg);
        }
        NV4097_SET_TRANSFORM_PROGRAM_LOAD => {
            rsx.vp_load_idx = (arg as usize) % crate::vp::VP_MAX_INSNS;
            rsx.vp_load_word = 0;
        }
        NV4097_SET_TRANSFORM_PROGRAM_START => {
            rsx.vp_start_pc = (arg as usize) % crate::vp::VP_MAX_INSNS;
        }
        m if (NV4097_SET_TRANSFORM_PROGRAM..NV4097_SET_TRANSFORM_PROGRAM + 128).contains(&m) => {
            rsx.vp_program[rsx.vp_load_idx][rsx.vp_load_word] = arg;
            rsx.vp_load_word += 1;
            if rsx.vp_load_word == 4 {
                rsx.vp_load_word = 0;
                rsx.vp_load_idx = (rsx.vp_load_idx + 1) % crate::vp::VP_MAX_INSNS;
                rsx.vp_loaded = true;
            }
        }
        NV4097_SET_TRANSFORM_CONSTANT_LOAD => {
            rsx.vp_const_idx = (arg as usize).min(crate::vp::VP_MAX_CONSTS - 1);
            rsx.vp_const_comp = 0;
        }
        m if (NV4097_SET_TRANSFORM_CONSTANT..NV4097_SET_TRANSFORM_CONSTANT + 128).contains(&m) => {
            let word_off = ((m - NV4097_SET_TRANSFORM_CONSTANT) / 4) as usize;
            let c_idx = rsx.vp_const_idx + (word_off / 4);
            let comp = word_off % 4;
            if c_idx < crate::vp::VP_MAX_CONSTS {
                rsx.vp_consts[c_idx][comp] = f32::from_bits(arg);
            }
        }
        NV4097_INLINE_ARRAY => {
            if rsx.inline_words.len() < 65536 {
                rsx.inline_words.push(arg);
            }
        }
        m if (NV4097_SET_VERTEX_DATA_ARRAY_OFFSET..NV4097_SET_VERTEX_DATA_ARRAY_OFFSET + 64)
            .contains(&m) =>
        {
            let idx = ((m - NV4097_SET_VERTEX_DATA_ARRAY_OFFSET) / 4) as usize;
            rsx.vertex_arrays[idx].location = ((arg >> 31) & 1) as u8;
            rsx.vertex_arrays[idx].offset = arg & 0x7FFF_FFFF;
        }
        m if (NV4097_SET_VERTEX_DATA_ARRAY_FORMAT..NV4097_SET_VERTEX_DATA_ARRAY_FORMAT + 64)
            .contains(&m) =>
        {
            let idx = ((m - NV4097_SET_VERTEX_DATA_ARRAY_FORMAT) / 4) as usize;
            rsx.vertex_arrays[idx].vtype = (arg & 0xF) as u8;
            rsx.vertex_arrays[idx].size = ((arg >> 4) & 0xF) as u8;
            rsx.vertex_arrays[idx].stride = ((arg >> 8) & 0xFF) as u8;
        }
        NV4097_SET_INDEX_ARRAY_ADDRESS => {
            rsx.index_array_offset = arg;
        }
        NV4097_SET_INDEX_ARRAY_DMA => {
            rsx.index_array_loc = (arg & 0xF) as u8;
            rsx.index_array_type = ((arg >> 4) & 0xF) as u8;
        }
        NV4097_DRAW_ARRAYS => {
            let first = arg & 0x00FF_FFFF;
            let count = ((arg >> 24) & 0xFF) + 1;
            draw_vertex_arrays(rsx, mem, first, count);
        }
        NV4097_DRAW_INDEX_ARRAY => {
            let first = arg & 0x00FF_FFFF;
            let count = ((arg >> 24) & 0xFF) + 1;
            draw_indexed_arrays(rsx, mem, first, count);
        }
        NV4097_SET_TEXTURE_OFFSET => {
            rsx.tex0.offset = arg;
        }
        NV4097_SET_TEXTURE_FORMAT => {
            // Bits 0..1: 1 = Local VRAM, 2 = Main RAM IO
            rsx.tex0.location = if (arg & 0x3) == 2 { 1 } else { 0 };
            rsx.tex0.format = ((arg >> 8) & 0xFF) as u8;
        }
        NV4097_SET_TEXTURE_CONTROL0 => {
            rsx.tex0.enabled = (arg & (1 << 31)) != 0;
        }
        NV4097_SET_TEXTURE_IMAGE_RECT => {
            rsx.tex0.width = (arg >> 16) & 0xFFFF;
            rsx.tex0.height = arg & 0xFFFF;
        }
        NV4097_SET_TEXTURE_CONTROL3 => {
            rsx.tex0.pitch = arg & 0xFFFFF;
        }
        NV4097_SET_BEGIN_END => {
            if arg == 0 {
                let mode = rsx.begin_mode;
                let verts = std::mem::take(&mut rsx.immediate_verts);
                if !verts.is_empty() {
                    rsx.stats.draw_calls += 1;
                    rsx.stats.drawn_vertices += verts.len() as u64;
                    crate::raster::draw_primitives(rsx, mem, mode, &verts);
                }
                let inline = std::mem::take(&mut rsx.inline_words);
                if !inline.is_empty() {
                    draw_inline_array(rsx, mem, mode, &inline);
                }
                rsx.begin_mode = 0;
            } else {
                rsx.begin_mode = arg;
                rsx.immediate_verts.clear();
                rsx.inline_words.clear();
            }
        }
        m if (NV4097_SET_VERTEX_DATA4F_M..NV4097_SET_VERTEX_DATA4F_M + 0x100).contains(&m) => {
            let rel = (m - NV4097_SET_VERTEX_DATA4F_M) / 4;
            let attr = (rel / 4) as usize;
            let comp = (rel % 4) as usize;
            let val = f32::from_bits(arg);
            match attr {
                0 => {
                    rsx.cur_vertex.pos[comp] = val;
                    if comp == 3 {
                        rsx.immediate_verts.push(rsx.cur_vertex);
                    }
                }
                3 => rsx.cur_vertex.color[comp] = val,
                8 if comp < 2 => rsx.cur_vertex.uv[comp] = val,
                _ => {}
            }
        }
        NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE => {
            // Real PS3 RSX hardware quirk: BACK_END_WRITE swaps byte 0 and byte 2
            // (exact inverse of cellGcmSetWriteBackEndLabelInline's byte-swap).
            let val = (arg & 0xFF00_FF00) | ((arg >> 16) & 0x0000_00FF) | ((arg << 16) & 0x00FF_0000);
            let addr = RSX_LABELS_ADDR.wrapping_add(rsx.semaphore_offset);
            let _ = mem.write_u32(addr, val);
        }
        NV4097_SET_COLOR_CLEAR_VALUE => {
            rsx.clear_color_argb = arg;
        }
        NV4097_CLEAR_SURFACE => {
            // Bit 4..7 = RGBA color clear channels
            if (arg & 0xF0) != 0 {
                clear_surface_color(rsx, mem);
            }
        }
        _ => {}
    }
}

fn clear_surface_color(rsx: &RsxEngine, mem: &MemoryBus) {
    let w = rsx.surface_clip_w.min(1920);
    let h = rsx.surface_clip_h.min(1080);
    let pitch = rsx.surface_color_pitch;
    let x_bytes = rsx.surface_clip_x.saturating_mul(4);
    let w_bytes = w.saturating_mul(4);
    if w == 0 || h == 0 || x_bytes.saturating_add(w_bytes) > pitch {
        return;
    }
    let Some(end_vram_off) = u64::from(rsx.surface_color_offset).checked_add(
        u64::from(rsx.surface_clip_y.saturating_add(h)).saturating_mul(u64::from(pitch)),
    ) else {
        return;
    };
    if end_vram_off > u64::from(crate::RSX_VRAM_APERTURE_SIZE) {
        return;
    }
    let Some(base) = RSX_VRAM_BASE.checked_add(rsx.surface_color_offset) else {
        return;
    };
    let pixel = rsx.clear_color_argb.to_be_bytes();
    let mut row = Vec::with_capacity((w as usize) * 4);
    for _ in 0..w {
        row.extend_from_slice(&pixel);
    }
    for y in 0..h {
        let Some(row_off) = (rsx.surface_clip_y + y).checked_mul(pitch) else {
            break;
        };
        let Some(x_off) = rsx.surface_clip_x.checked_mul(4) else {
            break;
        };
        let Some(addr) = base.checked_add(row_off).and_then(|a| a.checked_add(x_off)) else {
            break;
        };
        if mem.write_bytes(addr, &row).is_err() {
            break;
        }
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | (0xFF << 23) | (frac << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
}

fn read_vertex_attr(
    rsx: &RsxEngine,
    mem: &MemoryBus,
    slot_idx: usize,
    vert_idx: u32,
) -> Option<[f32; 4]> {
    let slot = rsx.vertex_arrays[slot_idx];
    if slot.size == 0 || slot.stride == 0 {
        return None;
    }
    let base = if slot.location == 0 {
        RSX_VRAM_BASE
    } else if rsx.io_base != 0 {
        rsx.io_base
    } else {
        RSX_VRAM_BASE
    };
    let addr = base
        .checked_add(slot.offset)?
        .checked_add(vert_idx.checked_mul(u32::from(slot.stride))?)?;
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    let n = usize::from(slot.size.min(4));
    match slot.vtype {
        // F32
        2 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                *dst = f32::from_bits(mem.read_u32(addr.wrapping_add((i as u32) * 4)).ok()?);
            }
        }
        // F16
        3 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                *dst = f16_to_f32(mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()?);
            }
        }
        // U8 normalized (0..255 -> 0.0..1.0)
        4 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                *dst = f32::from(mem.read_u8(addr.wrapping_add(i as u32)).ok()?) / 255.0;
            }
        }
        // S1 normalized i16
        1 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                let raw = mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()? as i16;
                *dst = f32::from(raw) / 32767.0;
            }
        }
        // S32K raw i16
        5 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                let raw = mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()? as i16;
                *dst = f32::from(raw);
            }
        }
        // U8 raw
        7 => {
            for (i, dst) in out.iter_mut().take(n).enumerate() {
                *dst = f32::from(mem.read_u8(addr.wrapping_add(i as u32)).ok()?);
            }
        }
        _ => return None,
    }
    Some(out)
}

fn transform_vertex(rsx: &RsxEngine, inputs: &[[f32; 4]; 16]) -> crate::raster::RsxVertex {
    if rsx.vp_loaded {
        let out = crate::vp::execute_vp(&rsx.vp_program, rsx.vp_start_pc, inputs, &rsx.vp_consts);
        let inv_w = if out.pos[3].is_finite() && out.pos[3].abs() > 1e-6 {
            1.0 / out.pos[3]
        } else {
            1.0
        };
        let ndc_x = out.pos[0] * inv_w;
        let ndc_y = out.pos[1] * inv_w;
        let ndc_z = out.pos[2] * inv_w;
        let pos = [
            ndc_x * rsx.viewport_scale[0] + rsx.viewport_offset[0],
            ndc_y * rsx.viewport_scale[1] + rsx.viewport_offset[1],
            ndc_z * rsx.viewport_scale[2] + rsx.viewport_offset[2],
            inv_w,
        ];
        let color = if out.color == [0.0; 4] {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            out.color
        };
        return crate::raster::RsxVertex {
            pos,
            color,
            uv: out.uv,
        };
    }

    let raw_pos = inputs[0];
    let pos = if raw_pos[0].abs() <= 2.0 && raw_pos[1].abs() <= 2.0 {
        [
            raw_pos[0] * rsx.viewport_scale[0] + rsx.viewport_offset[0],
            raw_pos[1] * rsx.viewport_scale[1] + rsx.viewport_offset[1],
            raw_pos[2],
            raw_pos[3],
        ]
    } else {
        raw_pos
    };
    let color = inputs[3];
    let uv = [inputs[8][0], inputs[8][1]];
    crate::raster::RsxVertex { pos, color, uv }
}

fn fetch_vertex(rsx: &RsxEngine, mem: &MemoryBus, vert_idx: u32) -> Option<crate::raster::RsxVertex> {
    let mut inputs = [[0.0f32, 0.0, 0.0, 1.0]; 16];
    inputs[3] = [1.0, 1.0, 1.0, 1.0];
    let mut has_pos = false;
    for (slot_idx, dst) in inputs.iter_mut().enumerate() {
        if let Some(v) = read_vertex_attr(rsx, mem, slot_idx, vert_idx) {
            *dst = v;
            if slot_idx == 0 {
                has_pos = true;
            }
        }
    }
    if !has_pos {
        return None;
    }
    Some(transform_vertex(rsx, &inputs))
}

fn draw_inline_array(rsx: &mut RsxEngine, mem: &MemoryBus, mode: u32, words: &[u32]) {
    if mode == 0 || words.is_empty() {
        return;
    }
    // Calculate per-vertex word stride from active vertex attribute slots (size > 0)
    let mut active: Vec<(usize, u8, u8, usize)> = Vec::new();
    let mut words_per_vert = 0usize;
    for i in 0..16 {
        let s = rsx.vertex_arrays[i];
        if s.size > 0 {
            let n_words = match s.vtype {
                2 => usize::from(s.size),                    // F32
                1 | 3 | 5 => usize::from(s.size).div_ceil(2), // 16-bit
                4 | 7 => usize::from(s.size).div_ceil(4),    // 8-bit
                _ => usize::from(s.size),
            };
            active.push((i, s.vtype, s.size, n_words));
            words_per_vert += n_words;
        }
    }
    if words_per_vert == 0 {
        return;
    }
    let vert_count = (words.len() / words_per_vert).min(4096);
    if vert_count == 0 {
        return;
    }
    let mut verts = Vec::with_capacity(vert_count);
    for v_i in 0..vert_count {
        let mut inputs = [[0.0f32, 0.0, 0.0, 1.0]; 16];
        inputs[3] = [1.0, 1.0, 1.0, 1.0];
        let mut cursor = v_i * words_per_vert;
        for &(slot_idx, vtype, size, n_words) in &active {
            let mut val = [0.0f32, 0.0, 0.0, 1.0];
            let n = usize::from(size.min(4));
            match vtype {
                2 => {
                    for c in 0..n {
                        val[c] = f32::from_bits(words[cursor + c]);
                    }
                }
                4 => {
                    let b = words[cursor].to_be_bytes();
                    for c in 0..n {
                        val[c] = f32::from(b[c]) / 255.0;
                    }
                }
                3 => {
                    for c in 0..n {
                        let w = words[cursor + c / 2];
                        let h = if (c & 1) == 0 { (w >> 16) as u16 } else { w as u16 };
                        val[c] = f16_to_f32(h);
                    }
                }
                _ => {
                    for c in 0..n.min(n_words) {
                        val[c] = f32::from_bits(words[cursor + c]);
                    }
                }
            }
            inputs[slot_idx] = val;
            cursor += n_words;
        }
        verts.push(transform_vertex(rsx, &inputs));
    }
    rsx.stats.draw_calls += 1;
    rsx.stats.drawn_vertices += verts.len() as u64;
    crate::raster::draw_primitives(rsx, mem, mode, &verts);
}

fn draw_vertex_arrays(rsx: &mut RsxEngine, mem: &MemoryBus, first: u32, count: u32) {
    let mode = rsx.begin_mode;
    if mode == 0 || count == 0 {
        return;
    }
    let n = count.min(4096);
    let mut verts = Vec::with_capacity(n as usize);
    for i in 0..n {
        if let Some(v) = fetch_vertex(rsx, mem, first.wrapping_add(i)) {
            verts.push(v);
        }
    }
    if !verts.is_empty() {
        rsx.stats.draw_calls += 1;
        rsx.stats.drawn_vertices += verts.len() as u64;
        crate::raster::draw_primitives(rsx, mem, mode, &verts);
    }
}

fn draw_indexed_arrays(rsx: &mut RsxEngine, mem: &MemoryBus, first: u32, count: u32) {
    let mode = rsx.begin_mode;
    if mode == 0 || count == 0 {
        return;
    }
    let base = if rsx.index_array_loc == 0 {
        RSX_VRAM_BASE
    } else if rsx.io_base != 0 {
        rsx.io_base
    } else {
        RSX_VRAM_BASE
    };
    let n = count.min(4096);
    let mut verts = Vec::with_capacity(n as usize);
    for i in 0..n {
        let idx_i = first.wrapping_add(i);
        let v_idx = if rsx.index_array_type == 1 {
            // U16 indices
            let Some(a) = base
                .checked_add(rsx.index_array_offset)
                .and_then(|x| x.checked_add(idx_i.wrapping_mul(2)))
            else {
                break;
            };
            match mem.read_u16(a) {
                Ok(v) => u32::from(v),
                Err(_) => break,
            }
        } else {
            // U32 indices
            let Some(a) = base
                .checked_add(rsx.index_array_offset)
                .and_then(|x| x.checked_add(idx_i.wrapping_mul(4)))
            else {
                break;
            };
            match mem.read_u32(a) {
                Ok(v) => v,
                Err(_) => break,
            }
        };
        if let Some(v) = fetch_vertex(rsx, mem, v_idx) {
            verts.push(v);
        }
    }
    if !verts.is_empty() {
        rsx.stats.draw_calls += 1;
        rsx.stats.drawn_vertices += verts.len() as u64;
        crate::raster::draw_primitives(rsx, mem, mode, &verts);
    }
}
