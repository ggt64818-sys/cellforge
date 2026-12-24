//! NV40 RSX command FIFO decoder and 2D surface operations.

use cellforge_memory::MemoryBus;

use crate::{RsxEngine, RSX_CTRL_ADDR, RSX_LABELS_ADDR, RSX_VRAM_BASE};

// NV406E / NV4097 method registers (byte offsets)
pub const NV406E_SET_REFERENCE: u32 = 0x0050;
pub const NV406E_SEMAPHORE_OFFSET: u32 = 0x0064;
pub const NV406E_SEMAPHORE_RELEASE: u32 = 0x006C;
pub const GCM_DRIVER_QUEUE_USER_COMMAND: u32 = 0xEB00; // cellGcmSetUserCommand (0x0004EB00, subch 7 + 0x0B00)
pub const NV4097_SET_SURFACE_CLIP_HORIZONTAL: u32 = 0x0200;
pub const NV4097_SET_SURFACE_CLIP_VERTICAL: u32 = 0x0204;
pub const NV4097_SET_SURFACE_FORMAT: u32 = 0x0208;
pub const NV4097_SET_SURFACE_COLOR_APITCH: u32 = 0x020C;
pub const NV4097_SET_SURFACE_COLOR_AOFFSET: u32 = 0x0210;
pub const NV4097_SET_ALPHA_TEST_ENABLE: u32 = 0x0304;
pub const NV4097_SET_ALPHA_FUNC: u32 = 0x0308;
pub const NV4097_SET_ALPHA_REF: u32 = 0x030C;
pub const NV4097_SET_BLEND_ENABLE: u32 = 0x0310;
pub const NV4097_SET_BLEND_FUNC_SFACTOR: u32 = 0x0314;
pub const NV4097_SET_BLEND_FUNC_DFACTOR: u32 = 0x0318;
pub const NV4097_SET_BLEND_EQUATION: u32 = 0x0320;
pub const NV4097_SET_COLOR_MASK: u32 = 0x0324;
pub const NV4097_SET_SCISSOR_HORIZONTAL: u32 = 0x08C0;
pub const NV4097_SET_SCISSOR_VERTICAL: u32 = 0x08C4;
pub const NV4097_SET_SHADER_PROGRAM: u32 = 0x08E4;
pub const NV4097_SET_VIEWPORT_OFFSET: u32 = 0x0A20;
pub const NV4097_SET_VIEWPORT_SCALE: u32 = 0x0A30;
pub const NV4097_SET_DEPTH_FUNC: u32 = 0x0A6C;
pub const NV4097_SET_DEPTH_MASK: u32 = 0x0A70;
pub const NV4097_SET_DEPTH_TEST_ENABLE: u32 = 0x0A74;
pub const NV4097_SET_CULL_FACE_ENABLE: u32 = 0x183C;
pub const NV4097_SET_TRANSFORM_PROGRAM: u32 = 0x0B80;
pub const NV4097_SET_VERTEX_DATA_ARRAY_OFFSET: u32 = 0x1680;
pub const NV4097_SET_VERTEX_DATA_BASE_OFFSET: u32 = 0x1738;
pub const NV4097_SET_VERTEX_DATA_BASE_INDEX: u32 = 0x173C;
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
pub const NV4097_SET_TEXTURE_ADDRESS: u32 = 0x1A08;
pub const NV4097_SET_TEXTURE_CONTROL0: u32 = 0x1A0C;
pub const NV4097_SET_TEXTURE_CONTROL1: u32 = 0x1A10;
pub const NV4097_SET_TEXTURE_IMAGE_RECT: u32 = 0x1A18;
pub const NV4097_SET_VERTEX_DATA4F_M: u32 = 0x1C00;
pub const NV4097_SET_SHADER_CONTROL: u32 = 0x1D60;
pub const NV4097_SET_SEMAPHORE_OFFSET: u32 = 0x1D6C;
pub const NV4097_BACK_END_WRITE_SEMAPHORE_RELEASE: u32 = 0x1D70;
pub const NV4097_TEXTURE_READ_SEMAPHORE_RELEASE: u32 = 0x1D74;
pub const NV4097_SET_SHADER_WINDOW: u32 = 0x1D88;
pub const NV4097_SET_COLOR_CLEAR_VALUE: u32 = 0x1D90;
pub const NV4097_CLEAR_SURFACE: u32 = 0x1D94;
pub const NV4097_SET_TRANSFORM_PROGRAM_LOAD: u32 = 0x1E9C;
pub const NV4097_SET_TRANSFORM_PROGRAM_START: u32 = 0x1EA0;
pub const NV4097_SET_TRANSFORM_CONSTANT_LOAD: u32 = 0x1EFC;
pub const NV4097_SET_TRANSFORM_CONSTANT: u32 = 0x1F00;
pub const NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK: u32 = 0x1FF4;

// NV0039 Memory-to-Memory DMA Transfer (Subchannel 1 = 0x2000)
pub const NV0039_SET_CONTEXT_DMA_BUFFER_IN: u32 = 0x2184;
pub const NV0039_SET_CONTEXT_DMA_BUFFER_OUT: u32 = 0x2188;
pub const NV0039_OFFSET_IN: u32 = 0x230C;
pub const NV0039_OFFSET_OUT: u32 = 0x2310;
pub const NV0039_PITCH_IN: u32 = 0x2314;
pub const NV0039_PITCH_OUT: u32 = 0x2318;
pub const NV0039_LINE_LENGTH_IN: u32 = 0x231C;
pub const NV0039_LINE_COUNT: u32 = 0x2320;
pub const NV0039_FORMAT: u32 = 0x2324;
pub const NV0039_BUFFER_NOTIFY: u32 = 0x2328;

// NV3062 Context Surfaces 2D (Subchannel 3 = 0x6000)
pub const NV3062_SET_CONTEXT_DMA_IMAGE_DESTIN: u32 = 0x6188;
pub const NV3062_SET_COLOR_FORMAT: u32 = 0x6300;
pub const NV3062_SET_PITCH: u32 = 0x6304;
pub const NV3062_SET_OFFSET_SOURCE: u32 = 0x6308;
pub const NV3062_SET_OFFSET_DESTIN: u32 = 0x630C;

// NV3089 Scaled Image from Memory (Subchannel 6 = 0xC000)
pub const NV3089_SET_CONTEXT_DMA_IMAGE: u32 = 0xC184;
pub const NV3089_SET_CONTEXT_SURFACE: u32 = 0xC198;
pub const NV3089_SET_COLOR_CONVERSION: u32 = 0xC2FC;
pub const NV3089_SET_COLOR_FORMAT: u32 = 0xC300;
pub const NV3089_SET_OPERATION: u32 = 0xC304;
pub const NV3089_CLIP_POINT: u32 = 0xC308;
pub const NV3089_CLIP_SIZE: u32 = 0xC30C;
pub const NV3089_IMAGE_OUT_POINT: u32 = 0xC310;
pub const NV3089_IMAGE_OUT_SIZE: u32 = 0xC314;
pub const NV3089_DS_DX: u32 = 0xC318;
pub const NV3089_DT_DY: u32 = 0xC31C;
pub const NV3089_IMAGE_IN_SIZE: u32 = 0xC400;
pub const NV3089_IMAGE_IN_FORMAT: u32 = 0xC404;
pub const NV3089_IMAGE_IN_OFFSET: u32 = 0xC408;
pub const NV3089_IMAGE_IN: u32 = 0xC40C;

// FIFO packet flags
const CELL_GCM_METHOD_FLAG_NON_INCREMENT: u32 = 0x4000_0000;
const CELL_GCM_METHOD_FLAG_JUMP: u32 = 0x2000_0000;
const CELL_GCM_METHOD_FLAG_CALL: u32 = 0x0000_0002;
const CELL_GCM_METHOD_FLAG_RETURN: u32 = 0x0002_0000;

#[inline(always)]
fn rsx_loc_base(rsx: &RsxEngine, loc: u8, offset: u32) -> u32 {
    if loc == 0 {
        RSX_VRAM_BASE
    } else if offset >= 0x1000_0000 {
        // Identity-mapped Main RAM EA returned by cellGcmMapMainMemory / AddressToOffset
        0
    } else if rsx.io_base != 0 {
        rsx.io_base
    } else {
        RSX_VRAM_BASE
    }
}

/// Processes NV40 commands from `get` up to `put` (or `max_cmds`), returning the new `get` address.
pub fn process_fifo(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mut get: u32,
    put: u32,
    max_cmds: usize,
) -> u32 {
    let mut executed = 0usize;
    let mut call_stack: [u32; 16] = [0; 16];
    let mut call_sp = 0usize;

    #[inline(always)]
    unsafe fn read_fifo_u32(
        addr: u32,
        mem: &MemoryBus,
        mem_base: *const u8,
        pages_ptr: *const u8,
    ) -> Option<u32> {
        if (addr & 0xFFFF) <= 0xFFFC && *pages_ptr.add((addr >> 16) as usize) != 0 {
            Some(u32::from_be(mem_base.add(addr as usize).cast::<u32>().read_unaligned()))
        } else {
            mem.read_u32(addr).ok()
        }
    }

    mem.with_batch_read_lock(|| {
        let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
        while get != put && executed < max_cmds {
            let Some(cmd) = (unsafe { read_fifo_u32(get, mem, mem_base, pages_ptr) }) else {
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
                if call_sp < 16 {
                    call_stack[call_sp] = get;
                    call_sp += 1;
                    let target = cmd & 0xFFFF_FFFC;
                    get = base.wrapping_add(target);
                }
                continue;
            }
            if (cmd & CELL_GCM_METHOD_FLAG_RETURN) != 0 {
                if call_sp > 0 {
                    call_sp -= 1;
                    get = call_stack[call_sp];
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
                    return;
                }
                let Some(arg) = (unsafe { read_fifo_u32(get, mem, mem_base, pages_ptr) }) else {
                    return;
                };
                get = get.wrapping_add(4);
                executed += 1;
                execute_method(rsx, mem, method, arg);
                if !non_inc {
                    method = method.wrapping_add(4);
                }
            }
        }
    });
    rsx.stats.fifo_commands += executed as u64;
    get
}

fn execute_method(rsx: &mut RsxEngine, mem: &MemoryBus, method: u32, arg: u32) {
    if rsx.collect_method_stats {
        *rsx.method_counts.entry(method).or_insert(0) += 1;
    }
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
        GCM_DRIVER_QUEUE_USER_COMMAND => {
            rsx.pending_user_commands.push_back(arg);
        }
        NV4097_SET_SURFACE_CLIP_HORIZONTAL => {
            rsx.surface_clip_x = arg & 0xFFFF;
            rsx.surface_clip_w = (arg >> 16) & 0xFFFF;
        }
        NV4097_SET_SURFACE_CLIP_VERTICAL => {
            rsx.surface_clip_y = arg & 0xFFFF;
            rsx.surface_clip_h = (arg >> 16) & 0xFFFF;
        }
        NV4097_SET_SURFACE_FORMAT => {
            rsx.surface_color_format = (arg & 0x1F) as u8;
        }
        NV4097_SET_SURFACE_COLOR_AOFFSET => {
            rsx.surface_color_offset = arg;
        }
        NV4097_SET_SURFACE_COLOR_APITCH => {
            rsx.surface_color_pitch = arg;
        }
        NV4097_SET_ALPHA_TEST_ENABLE => {
            rsx.alpha_test.enabled = arg != 0;
        }
        NV4097_SET_ALPHA_FUNC => {
            rsx.alpha_test.func = arg;
        }
        NV4097_SET_ALPHA_REF => {
            rsx.alpha_test.ref_val = (arg & 0xFF) as u8;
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
        NV4097_SET_BLEND_EQUATION => {
            rsx.blend_equation = arg;
        }
        NV4097_SET_COLOR_MASK => {
            rsx.color_mask = arg;
        }
        NV4097_SET_DEPTH_FUNC => {
            rsx.depth_func = arg;
        }
        NV4097_SET_DEPTH_TEST_ENABLE => {
            rsx.depth_test_enable = arg != 0;
        }
        NV4097_SET_DEPTH_MASK => {
            rsx.depth_write_enable = arg != 0;
        }
        NV4097_SET_CULL_FACE_ENABLE => {
            rsx.cull_face_enable = arg != 0;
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
        NV4097_SET_SHADER_PROGRAM => {
            rsx.fp_program_loc = if (arg & 3) == 2 { 1 } else { 0 };
            rsx.fp_program_offset = arg & !3;
        }
        NV4097_SET_SHADER_CONTROL => {
            rsx.fp_control = arg;
        }
        NV4097_SET_SHADER_WINDOW => {
            rsx.shader_window = arg;
        }
        NV4097_SET_VERTEX_ATTRIB_OUTPUT_MASK => {
            rsx.vp_output_mask = arg;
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
                rsx.vp_cache_dirty = true;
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
                rsx.gpu_consts_dirty = true;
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
        NV4097_SET_VERTEX_DATA_BASE_OFFSET => {
            rsx.vertex_base_offset = arg;
        }
        NV4097_SET_VERTEX_DATA_BASE_INDEX => {
            rsx.vertex_base_index = arg;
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
            if rsx.begin_mode != 0 && count > 0 && !hw_should_skip_draw(rsx) {
                rsx.pending_array_runs.push((first, count));
            }
        }
        NV4097_DRAW_INDEX_ARRAY => {
            let first = arg & 0x00FF_FFFF;
            let count = ((arg >> 24) & 0xFF) + 1;
            if rsx.begin_mode != 0 && count > 0 && !hw_should_skip_draw(rsx) {
                rsx.pending_index_runs.push((first, count));
            }
        }
        m if (NV4097_SET_TEXTURE_CONTROL3..NV4097_SET_TEXTURE_CONTROL3 + 64).contains(&m) => {
            let unit = ((m - NV4097_SET_TEXTURE_CONTROL3) / 4) as usize;
            rsx.textures[unit].pitch = arg & 0xFFFFF;
        }
        m if (NV4097_SET_TEXTURE_OFFSET..NV4097_SET_TEXTURE_OFFSET + 0x200).contains(&m) => {
            let rel = m - NV4097_SET_TEXTURE_OFFSET;
            let unit = (rel / 0x20) as usize;
            match rel % 0x20 {
                0x00 => rsx.textures[unit].offset = arg,
                0x04 => {
                    // Bits 0..1: 1 = Local VRAM, 2 = Main RAM IO
                    rsx.textures[unit].location = if (arg & 0x3) == 2 { 1 } else { 0 };
                    rsx.textures[unit].format = ((arg >> 8) & 0xFF) as u8;
                }
                0x08 => {
                    rsx.textures[unit].wrap_s = (arg & 0xF) as u8;
                    rsx.textures[unit].wrap_t = ((arg >> 8) & 0xF) as u8;
                }
                0x0C => {
                    rsx.textures[unit].enabled = (arg & (1 << 31)) != 0;
                }
                0x10 => {
                    rsx.textures[unit].remap = arg;
                }
                0x18 => {
                    rsx.textures[unit].width = (arg >> 16) & 0xFFFF;
                    rsx.textures[unit].height = arg & 0xFFFF;
                }
                _ => {}
            }
        }
        NV4097_SET_BEGIN_END => {
            if arg == 0 {
                let mode = rsx.begin_mode;
                if !rsx.pending_array_runs.is_empty() {
                    let t_vp = std::time::Instant::now();
                    let runs = std::mem::take(&mut rsx.pending_array_runs);
                    let handled_on_gpu = rsx.hw_vulkan
                        && !rsx.gpu_vp_disabled
                        && try_record_gpu_vp_arrays(rsx, mem, mode, &runs);
                    if !handled_on_gpu {
                        for &(first, count) in &runs {
                            draw_vertex_arrays(rsx, mem, first, count);
                        }
                    }
                    rsx.pending_array_runs = runs;
                    rsx.pending_array_runs.clear();
                    rsx.prof_vp_ns += t_vp.elapsed().as_nanos() as u64;
                }
                if !rsx.pending_index_runs.is_empty() {
                    let t_vp = std::time::Instant::now();
                    let runs = std::mem::take(&mut rsx.pending_index_runs);
                    let handled_on_gpu = rsx.hw_vulkan
                        && !rsx.gpu_vp_disabled
                        && try_record_gpu_vp_indexed(rsx, mem, mode, &runs);
                    if !handled_on_gpu {
                        flush_indexed_runs(rsx, mem, &runs);
                    }
                    rsx.pending_index_runs = runs;
                    rsx.pending_index_runs.clear();
                    rsx.prof_vp_ns += t_vp.elapsed().as_nanos() as u64;
                }
                if !rsx.immediate_verts.is_empty() {
                    let t_rec = std::time::Instant::now();
                    let verts = std::mem::take(&mut rsx.immediate_verts);
                    rsx.stats.draw_calls += 1;
                    rsx.stats.drawn_vertices += verts.len() as u64;
                    if rsx.hw_vulkan {
                        record_hw_draw(rsx, mem, mode, &verts);
                    } else {
                        ensure_active_fp(rsx, mem);
                        crate::raster::draw_primitives(rsx, mem, mode, &verts);
                    }
                    rsx.immediate_verts = verts;
                    rsx.immediate_verts.clear();
                    rsx.prof_raster_ns += t_rec.elapsed().as_nanos() as u64;
                }
                if !rsx.inline_words.is_empty() {
                    let inline = std::mem::take(&mut rsx.inline_words);
                    draw_inline_array(rsx, mem, mode, &inline);
                    rsx.inline_words = inline;
                    rsx.inline_words.clear();
                }
                rsx.begin_mode = 0;
            } else {
                rsx.begin_mode = arg;
                rsx.immediate_verts.clear();
                rsx.pending_index_runs.clear();
                rsx.pending_array_runs.clear();
                rsx.inline_words.clear();
                rsx.vtx_cache_epoch = rsx.vtx_cache_epoch.wrapping_add(1);
                if rsx.vtx_cache_epoch == 0 {
                    rsx.vtx_cache_gen.fill(0);
                    rsx.vtx_cache_epoch = 1;
                }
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
        NV0039_SET_CONTEXT_DMA_BUFFER_IN => {
            rsx.dma_in_loc = if arg == 0xFEED_0001 { 1 } else { 0 };
        }
        NV0039_SET_CONTEXT_DMA_BUFFER_OUT => {
            rsx.dma_out_loc = if arg == 0xFEED_0001 { 1 } else { 0 };
        }
        NV0039_OFFSET_IN => rsx.dma_offset_in = arg,
        NV0039_OFFSET_OUT => rsx.dma_offset_out = arg,
        NV0039_PITCH_IN => rsx.dma_pitch_in = arg,
        NV0039_PITCH_OUT => rsx.dma_pitch_out = arg,
        NV0039_LINE_LENGTH_IN => rsx.dma_line_len = arg,
        NV0039_LINE_COUNT => rsx.dma_line_count = arg,
        NV0039_FORMAT => {}
        NV0039_BUFFER_NOTIFY => {
            let src_base = rsx_loc_base(rsx, rsx.dma_in_loc, rsx.dma_offset_in);
            let dst_base = rsx_loc_base(rsx, rsx.dma_out_loc, rsx.dma_offset_out);
            let len = rsx.dma_line_len.min(16 * 1024 * 1024) as usize;
            let lines = rsx.dma_line_count.min(4096);
            if len > 0 && lines > 0 {
                let t_dma = std::time::Instant::now();
                let mut buf = vec![0u8; len];
                for y in 0..lines {
                    let s_off = rsx.dma_offset_in.wrapping_add(y.wrapping_mul(rsx.dma_pitch_in));
                    let d_off = rsx.dma_offset_out.wrapping_add(y.wrapping_mul(rsx.dma_pitch_out));
                    if mem.read_bytes(src_base.wrapping_add(s_off), &mut buf).is_ok() {
                        let _ = mem.write_bytes(dst_base.wrapping_add(d_off), &buf);
                    }
                }
                if rsx.dma_out_loc == 0 && !rsx.hw_uploaded_textures.is_empty() {
                    let dst_start = rsx.dma_offset_out;
                    let dst_end = dst_start.saturating_add(rsx.dma_pitch_out.saturating_mul(lines).max(len as u32));
                    rsx.hw_uploaded_textures.retain(|k| {
                        k.location != 0 || k.offset >= dst_end || k.offset.saturating_add(k.pitch.saturating_mul(k.height)) <= dst_start
                    });
                }
                rsx.dma_transfers += 1;
                rsx.prof_blit_ns += t_dma.elapsed().as_nanos() as u64;
            }
        }
        0x1FD8 => {
            // NV4097_INVALIDATE_L2: Main RAM textures (e.g. dynamic font atlases) may have been updated by CPU/SPU
            if !rsx.hw_uploaded_textures.is_empty() {
                rsx.hw_uploaded_textures.retain(|k| k.location == 0);
            }
        }
        NV3062_SET_CONTEXT_DMA_IMAGE_DESTIN => {
            rsx.blit_dst_loc = if arg == 0xFEED_0001 { 1 } else { 0 };
        }
        NV3062_SET_COLOR_FORMAT => rsx.blit_dst_fmt = arg,
        NV3062_SET_PITCH => rsx.blit_dst_pitch = (arg >> 16) & 0xFFFF,
        NV3062_SET_OFFSET_SOURCE => {}
        NV3062_SET_OFFSET_DESTIN => rsx.blit_dst_offset = arg,
        NV3089_SET_CONTEXT_DMA_IMAGE => {
            rsx.blit_src_loc = if arg == 0xFEED_0001 { 1 } else { 0 };
        }
        NV3089_SET_CONTEXT_SURFACE | NV3089_SET_COLOR_CONVERSION | NV3089_SET_OPERATION => {}
        NV3089_SET_COLOR_FORMAT => rsx.blit_src_fmt = arg,
        NV3089_CLIP_POINT => {
            rsx.blit_clip_x = arg & 0xFFFF;
            rsx.blit_clip_y = (arg >> 16) & 0xFFFF;
        }
        NV3089_CLIP_SIZE => {
            rsx.blit_clip_w = arg & 0xFFFF;
            rsx.blit_clip_h = (arg >> 16) & 0xFFFF;
        }
        NV3089_IMAGE_OUT_POINT => {
            rsx.blit_out_x = arg & 0xFFFF;
            rsx.blit_out_y = (arg >> 16) & 0xFFFF;
        }
        NV3089_IMAGE_OUT_SIZE => {
            rsx.blit_out_w = arg & 0xFFFF;
            rsx.blit_out_h = (arg >> 16) & 0xFFFF;
        }
        NV3089_DS_DX => rsx.blit_ds_dx = arg,
        NV3089_DT_DY => rsx.blit_dt_dy = arg,
        NV3089_IMAGE_IN_SIZE => {
            rsx.blit_in_w = arg & 0xFFFF;
            rsx.blit_in_h = (arg >> 16) & 0xFFFF;
        }
        NV3089_IMAGE_IN_FORMAT => {
            rsx.blit_in_pitch = arg & 0xFFFF;
        }
        NV3089_IMAGE_IN_OFFSET => rsx.blit_in_offset = arg,
        NV3089_IMAGE_IN => {
            if !rsx.hw_vulkan {
                let t0 = std::time::Instant::now();
                execute_nv3089_blit(rsx, mem, arg);
                rsx.prof_blit_ns += t0.elapsed().as_nanos() as u64;
            }
        }
        _ => {
            if rsx.collect_method_stats {
                *rsx.unhandled_methods.entry(method).or_insert(0) += 1;
            }
        }
    }
}

fn execute_nv3089_blit(rsx: &mut RsxEngine, mem: &MemoryBus, in_point: u32) {
    let bpp: u32 = if rsx.blit_dst_fmt == 4 || rsx.blit_src_fmt == 7 {
        2
    } else {
        4
    };
    let src_base = if rsx.blit_src_loc == 1 && rsx.io_base != 0 {
        rsx.io_base
    } else {
        RSX_VRAM_BASE
    };
    let dst_base = if rsx.blit_dst_loc == 1 && rsx.io_base != 0 {
        rsx.io_base
    } else {
        RSX_VRAM_BASE
    };
    let w = rsx.blit_clip_w.min(rsx.blit_out_w).min(4096);
    let h = rsx.blit_clip_h.min(rsx.blit_out_h).min(4096);
    static DUMP_BLITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *DUMP_BLITS.get_or_init(|| std::env::var("CELLFORGE_DUMP_BLITS").is_ok())
        && rsx.blit_count < 25
    {
        eprintln!(
            "[BLIT #{}] src=(loc={} off=0x{:X} pitch={} {}x{}) dst=(loc={} off=0x{:X} pitch={} fmt={}) out=({},{},{}x{}) clip=({},{},{}x{}) dsdx=0x{:X} dtdy=0x{:X} in_pt=0x{:X}",
            rsx.blit_count,
            rsx.blit_src_loc,
            rsx.blit_in_offset,
            rsx.blit_in_pitch,
            rsx.blit_in_w,
            rsx.blit_in_h,
            rsx.blit_dst_loc,
            rsx.blit_dst_offset,
            rsx.blit_dst_pitch,
            rsx.blit_dst_fmt,
            rsx.blit_out_x,
            rsx.blit_out_y,
            rsx.blit_out_w,
            rsx.blit_out_h,
            rsx.blit_clip_x,
            rsx.blit_clip_y,
            rsx.blit_clip_w,
            rsx.blit_clip_h,
            rsx.blit_ds_dx,
            rsx.blit_dt_dy,
            in_point,
        );
    }
    if w == 0 || h == 0 || rsx.blit_in_pitch == 0 || rsx.blit_dst_pitch == 0 {
        return;
    }
    let in_x0 = (in_point & 0xFFFF) >> 4;
    let in_y0 = ((in_point >> 16) & 0xFFFF) >> 4;
    let dst_x0 = rsx.blit_clip_x.max(rsx.blit_out_x);
    let dst_y0 = rsx.blit_clip_y.max(rsx.blit_out_y);

    // Fast path: 1:1 copy (ds_dx == 1.0 && dt_dy == 1.0 in 12.20 fixed point)
    if rsx.blit_ds_dx == 0x0010_0000 && rsx.blit_dt_dy == 0x0010_0000 {
        let row_bytes = (w * bpp) as usize;
        let mut row = vec![0u8; row_bytes];
        for y in 0..h {
            let s_off = rsx
                .blit_in_offset
                .wrapping_add((in_y0 + y).wrapping_mul(rsx.blit_in_pitch))
                .wrapping_add(in_x0.wrapping_mul(bpp));
            let d_off = rsx
                .blit_dst_offset
                .wrapping_add((dst_y0 + y).wrapping_mul(rsx.blit_dst_pitch))
                .wrapping_add(dst_x0.wrapping_mul(bpp));
            if mem.read_bytes(src_base.wrapping_add(s_off), &mut row).is_ok() {
                let _ = mem.write_bytes(dst_base.wrapping_add(d_off), &row);
            }
        }
    } else {
        // Scaled 2D blit (12.20 fixed point step) using row-buffered I/O for high FPS
        let bpp_usize = bpp as usize;
        let src_row_bytes = (rsx.blit_in_w.min(4096) * bpp) as usize;
        let dst_row_bytes = (w * bpp) as usize;
        if src_row_bytes == 0 || dst_row_bytes == 0 {
            return;
        }
        let mut src_row = vec![0u8; src_row_bytes];
        let mut dst_row = vec![0u8; dst_row_bytes];
        let mut sy_fp = (u64::from(in_point >> 16) << 16) as i64;
        let dt_dy = i64::from(rsx.blit_dt_dy as i32);
        let ds_dx = i64::from(rsx.blit_ds_dx as i32);
        let max_sx = rsx.blit_in_w.min(4096).saturating_sub(1) as i64;
        let max_sy = rsx.blit_in_h.saturating_sub(1) as i64;
        for y in 0..h {
            let sy = (sy_fp >> 20).clamp(0, max_sy) as u32;
            let s_row_addr = src_base
                .wrapping_add(rsx.blit_in_offset)
                .wrapping_add(sy.wrapping_mul(rsx.blit_in_pitch));
            let d_row_addr = dst_base
                .wrapping_add(rsx.blit_dst_offset)
                .wrapping_add((dst_y0 + y).wrapping_mul(rsx.blit_dst_pitch))
                .wrapping_add(dst_x0.wrapping_mul(bpp));
            if mem.read_bytes(s_row_addr, &mut src_row).is_ok() {
                let mut sx_fp = (u64::from(in_point & 0xFFFF) << 16) as i64;
                for x in 0..(w as usize) {
                    let sx = (sx_fp >> 20).clamp(0, max_sx) as usize;
                    let s_i = sx * bpp_usize;
                    let d_i = x * bpp_usize;
                    dst_row[d_i..d_i + bpp_usize].copy_from_slice(&src_row[s_i..s_i + bpp_usize]);
                    sx_fp += ds_dx;
                }
                let _ = mem.write_bytes(d_row_addr, &dst_row);
            }
            sy_fp += dt_dy;
        }
    }
    rsx.blit_count += 1;
}

fn upload_hw_tex(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    tex: &crate::raster::RsxTextureUnit,
) -> Option<crate::HwTexKey> {
    if !tex.enabled || tex.width == 0 || tex.height == 0 {
        return None;
    }
    let key = crate::HwTexKey {
        offset: tex.offset,
        location: tex.location,
        format: tex.format,
        width: tex.width,
        height: tex.height,
        pitch: tex.pitch,
        remap: tex.remap & 0xFFFF,
        wrap_s: tex.wrap_s,
        wrap_t: tex.wrap_t,
    };
    if !rsx.hw_uploaded_textures.contains(&key) {
        if let Some(rgba) = crate::texture::decode_texture_rgba8(tex, rsx.io_base, mem) {
            rsx.hw_uploaded_textures.insert(key);
            rsx.hw_pending_textures.push((key, rgba));
        }
    }
    Some(key)
}

/// Uploads texture unit 0, automatically detecting 3-plane YUV420 Bink video (`tex0=Y`,
/// `tex1=cR`, `tex2=cB` at half resolution, `0xA1 = B8|LN`) and decoding full-color RGB.
fn upload_hw_tex0(rsx: &mut RsxEngine, mem: &MemoryBus) -> Option<crate::HwTexKey> {
    let tex0 = rsx.textures[0];
    if !tex0.enabled || tex0.width == 0 || tex0.height == 0 {
        return None;
    }
    let tex1 = rsx.textures[1];
    let tex2 = rsx.textures[2];
    let b8_ln = crate::texture::CELL_GCM_TEXTURE_B8 | crate::texture::CELL_GCM_TEXTURE_LN;
    if (tex0.format & 0xBF) == b8_ln
        && tex1.enabled
        && tex2.enabled
        && (tex1.format & 0xBF) == b8_ln
        && (tex2.format & 0xBF) == b8_ln
        && tex1.width * 2 == tex0.width
        && tex1.height * 2 == tex0.height
        && tex2.width == tex1.width
        && tex2.height == tex1.height
    {
        let key = crate::HwTexKey {
            offset: tex0.offset,
            location: tex0.location,
            format: tex0.format,
            width: tex0.width,
            height: tex0.height,
            pitch: tex0.pitch,
            remap: tex0.remap & 0xFFFF,
            wrap_s: tex0.wrap_s,
            wrap_t: tex0.wrap_t,
        };
        if let Some(rgba) = crate::texture::decode_yuv420_rgba8(&tex0, &tex1, &tex2, rsx.io_base, mem) {
            rsx.hw_uploaded_textures.insert(key);
            rsx.hw_pending_textures.push((key, rgba));
        }
        return Some(key);
    }
    upload_hw_tex(rsx, mem, &tex0)
}

fn fp_uses_t4_mask(rsx: &mut RsxEngine, mem: &MemoryBus) -> bool {
    let off = rsx.fp_program_offset;
    if off == 0 {
        return false;
    }
    let loc = rsx.fp_program_loc;
    let ctrl = rsx.fp_control;
    if let Some((cloc, coff, cctrl, uses)) = rsx.cached_fp_t4 {
        if cloc == loc && coff == off && cctrl == ctrl {
            return uses;
        }
    }
    let base = rsx_loc_base(rsx, loc, off);
    let key = (loc, off, ctrl);
    let cur_w0 = mem.read_u32(base.wrapping_add(off)).ok();
    if let Some(p) = rsx.fp_cache.get(&key).filter(|p| Some(p.first_word) == cur_w0) {
        let uses = p.early_alpha_from_t4_zw;
        rsx.cached_fp_t4 = Some((loc, off, ctrl, uses));
        return uses;
    }
    if let Some(p) = crate::fp::decode_fp(mem, base, off, ctrl) {
        let uses = p.early_alpha_from_t4_zw;
        if rsx.fp_cache.len() > 2048 {
            rsx.fp_cache.clear();
        }
        rsx.fp_cache.insert(key, p);
        rsx.cached_fp_t4 = Some((loc, off, ctrl, uses));
        uses
    } else {
        rsx.cached_fp_t4 = Some((loc, off, ctrl, false));
        false
    }
}

fn record_hw_draw(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mode: u32,
    verts: &[crate::raster::RsxVertex],
) {
    if (rsx.color_mask & 0x0101_0101) == 0 {
        return;
    }
    let surf_w = rsx.surface_clip_w;
    let surf_h = rsx.surface_clip_h;
    // Only record draws targeting the primary full-res display surface (skip offscreen half-res bloom buffers)
    if surf_w < 640 || surf_h < 480 {
        return;
    }
    let tex0 = rsx.textures[0];
    // Skip opaque fullscreen blit/overwrite from an offscreen RT whose VRAM copy is empty in HW Vulkan
    if !rsx.blend.enabled
        && tex0.enabled
        && tex0.offset != rsx.surface_color_offset
        && (rsx.hw_skipped_rts.contains(&tex0.offset)
            || rsx.hw_primary_rt == Some(tex0.offset))
    {
        return;
    }
    rsx.hw_drawn_rts.insert(rsx.surface_color_offset);
    // Skip half-res lightmap/bloom fullscreen overwrite pass (scene is already rendered directly to swapchain)
    if !rsx.blend.enabled
        && tex0.enabled
        && tex0.width > 0
        && tex0.width * 2 == surf_w
        && tex0.height * 2 == surf_h
    {
        return;
    }

    let tex_key = upload_hw_tex0(rsx, mem);
    let mask_tex_key = if rsx.textures[4].enabled && fp_uses_t4_mask(rsx, mem) {
        let tex4 = rsx.textures[4];
        upload_hw_tex(rsx, mem, &tex4)
    } else {
        None
    };

    let to_hw = |v: &crate::raster::RsxVertex| crate::HwVertex {
        pos: [v.pos[0], v.pos[1]],
        uv: v.uv,
        uv2: v.uv2,
        color: [
            (v.color[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (v.color[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (v.color[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (v.color[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        ],
    };
    let valid_tri = |a: &crate::raster::RsxVertex,
                     b: &crate::raster::RsxVertex,
                     c: &crate::raster::RsxVertex| {
        a.pos[0].is_finite()
            && a.pos[1].is_finite()
            && b.pos[0].is_finite()
            && b.pos[1].is_finite()
            && c.pos[0].is_finite()
            && c.pos[1].is_finite()
            && a.pos[3] > 0.0
            && b.pos[3] > 0.0
            && c.pos[3] > 0.0
    };

    let first_vertex = rsx.hw_vertices.len() as u32;
    match mode {
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLES => {
            for tri in verts.chunks_exact(3) {
                if valid_tri(&tri[0], &tri[1], &tri[2]) {
                    rsx.hw_vertices.push(to_hw(&tri[0]));
                    rsx.hw_vertices.push(to_hw(&tri[1]));
                    rsx.hw_vertices.push(to_hw(&tri[2]));
                }
            }
        }
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_STRIP => {
            for i in 0..verts.len().saturating_sub(2) {
                let (a, b, c) = if i % 2 == 0 {
                    (&verts[i], &verts[i + 1], &verts[i + 2])
                } else {
                    (&verts[i + 1], &verts[i], &verts[i + 2])
                };
                if valid_tri(a, b, c) {
                    rsx.hw_vertices.push(to_hw(a));
                    rsx.hw_vertices.push(to_hw(b));
                    rsx.hw_vertices.push(to_hw(c));
                }
            }
        }
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_FAN => {
            if verts.len() >= 3 {
                for i in 1..(verts.len() - 1) {
                    if valid_tri(&verts[0], &verts[i], &verts[i + 1]) {
                        rsx.hw_vertices.push(to_hw(&verts[0]));
                        rsx.hw_vertices.push(to_hw(&verts[i]));
                        rsx.hw_vertices.push(to_hw(&verts[i + 1]));
                    }
                }
            }
        }
        crate::raster::CELL_GCM_PRIMITIVE_QUADS => {
            for quad in verts.chunks_exact(4) {
                if valid_tri(&quad[0], &quad[1], &quad[2]) {
                    rsx.hw_vertices.push(to_hw(&quad[0]));
                    rsx.hw_vertices.push(to_hw(&quad[1]));
                    rsx.hw_vertices.push(to_hw(&quad[2]));
                }
                if valid_tri(&quad[0], &quad[2], &quad[3]) {
                    rsx.hw_vertices.push(to_hw(&quad[0]));
                    rsx.hw_vertices.push(to_hw(&quad[2]));
                    rsx.hw_vertices.push(to_hw(&quad[3]));
                }
            }
        }
        _ => {}
    }

    let vertex_count = (rsx.hw_vertices.len() as u32) - first_vertex;
    if vertex_count == 0 {
        return;
    }

    let s_rgb = rsx.blend.sfactor & 0xFFFF;
    let d_rgb = rsx.blend.dfactor & 0xFFFF;
    let blend = if !rsx.blend.enabled {
        crate::HwBlendMode::Opaque
    } else if d_rgb == crate::raster::NV40_BLEND_ONE
        || (s_rgb == crate::raster::NV40_BLEND_ONE
            && d_rgb == crate::raster::NV40_BLEND_ONE_MINUS_SRC_COLOR)
    {
        crate::HwBlendMode::Additive
    } else {
        crate::HwBlendMode::Alpha
    };

    let scissor = if rsx.scissor.enabled {
        Some([rsx.scissor.x, rsx.scissor.y, rsx.scissor.w, rsx.scissor.h])
    } else {
        None
    };

    if trace_rsx_flip() == Some(rsx.stats.flip_count) {
        let v0 = verts.first().copied().unwrap_or_default();
        eprintln!(
            "[RSX-TRACE f={}] CPU-DRAW #{} rt=0x{:X} clip={}x{} mode={} v={} v0=({:.1},{:.1},{:.2},{:.2}) col=({:.2},{:.2},{:.2},{:.2}) uv=({:.2},{:.2}) tex0=({} 0x{:X} {}x{} fmt=0x{:X}) fp=0x{:X} blend={:?} dt={}",
            rsx.stats.flip_count,
            rsx.hw_draws.len(),
            rsx.surface_color_offset,
            rsx.surface_clip_w,
            rsx.surface_clip_h,
            mode,
            vertex_count,
            v0.pos[0],
            v0.pos[1],
            v0.pos[2],
            v0.pos[3],
            v0.color[0],
            v0.color[1],
            v0.color[2],
            v0.color[3],
            v0.uv[0],
            v0.uv[1],
            tex0.enabled as u8,
            tex0.offset,
            tex0.width,
            tex0.height,
            tex0.format,
            rsx.fp_program_offset,
            blend,
            rsx.depth_test_enable as u8,
        );
    }
    rsx.hw_draws.push(crate::HwDrawCmd {
        kind: crate::HwDrawKind::Cpu {
            first_vertex,
            vertex_count,
        },
        tex_key,
        mask_tex_key,
        blend,
        scissor,
        depth_test: rsx.depth_test_enable,
        depth_write: rsx.depth_write_enable,
        depth_func: rsx.depth_func,
    });
}

/// Coalesces interleaved vertex attribute streams (same `stride` and nearby `base_addr`)
/// into a single `memcpy` per vertex buffer into `gpu_data`, with zero redundant zero-fill!
#[allow(clippy::too_many_arguments)]
unsafe fn copy_gpu_attrs_coalesced(
    attrs: &[PreparedAttr],
    inputs_mask: u16,
    min_vtx: u32,
    max_vtx: u32,
    mem_base: *const u8,
    pages_ptr: *const u8,
    gpu_data: &mut Vec<u32>,
    attr_descs: &mut [crate::GpuAttrDesc; 16],
) -> bool {
    let vtx_span = max_vtx - min_vtx;
    // Collect active attributes that are read by the VP
    let mut active = [0usize; 16];
    let mut n_active = 0usize;
    for (i, attr) in attrs.iter().enumerate() {
        if (inputs_mask & (1u16 << attr.slot_idx)) != 0 {
            active[n_active] = i;
            n_active += 1;
        }
    }
    if n_active == 0 {
        return true;
    }

    // Group interleaved attributes: same `stride` and within `stride` bytes of group's min `base_addr`
    let mut done = [false; 16];
    for i in 0..n_active {
        if done[i] {
            continue;
        }
        let a0 = &attrs[active[i]];
        let stride = a0.stride;
        let mut grp_min = a0.base_addr;
        let mut grp_max_end = a0.base_addr.saturating_add(a0.byte_len);
        let mut grp_members = [0usize; 16];
        let mut grp_len = 0usize;

        // First pass: find group min/max for attributes interleaved in the same vertex buffer
        for j in i..n_active {
            if done[j] {
                continue;
            }
            let aj = &attrs[active[j]];
            if aj.stride == stride && stride > 0 {
                let lo = grp_min.min(aj.base_addr);
                let hi = grp_max_end.max(aj.base_addr.saturating_add(aj.byte_len));
                if hi.saturating_sub(lo) <= stride.max(64) {
                    grp_min = lo;
                    grp_max_end = hi;
                    grp_members[grp_len] = active[j];
                    grp_len += 1;
                    done[j] = true;
                }
            }
        }
        if grp_len == 0 {
            grp_members[0] = active[i];
            grp_len = 1;
            done[i] = true;
        }

        let elem_span = grp_max_end.saturating_sub(grp_min);
        let Some(start_off) = min_vtx.checked_mul(stride) else {
            return false;
        };
        let Some(start_addr) = grp_min.checked_add(start_off) else {
            return false;
        };
        let Some(span_bytes) = vtx_span
            .checked_mul(stride)
            .and_then(|s| s.checked_add(elem_span))
        else {
            return false;
        };
        if span_bytes == 0 || span_bytes > 8 * 1024 * 1024 {
            return false;
        }
        let end_addr = u64::from(start_addr) + u64::from(span_bytes);
        if end_addr > (1u64 << 32) {
            return false;
        }
        let p0 = (start_addr >> 16) as usize;
        let p1 = ((end_addr - 1) >> 16) as usize;
        for p in p0..=p1 {
            if *pages_ptr.add(p) == 0 {
                return false;
            }
        }

        let grp_byte_offset = (gpu_data.len() * 4) as u32;
        let n_words = (span_bytes as usize).div_ceil(4);
        let old_len = gpu_data.len();
        gpu_data.reserve(n_words);
        // Zero only the final padding word (if `span_bytes` isn't 4-byte aligned) and copy raw bytes directly
        gpu_data.as_mut_ptr().add(old_len + n_words - 1).write(0);
        std::ptr::copy_nonoverlapping(
            mem_base.add(start_addr as usize),
            gpu_data.as_mut_ptr().add(old_len).cast::<u8>(),
            span_bytes as usize,
        );
        gpu_data.set_len(old_len + n_words);

        for &idx in &grp_members[..grp_len] {
            let am = &attrs[idx];
            attr_descs[am.slot_idx] = crate::GpuAttrDesc {
                byte_offset: grp_byte_offset + (am.base_addr - grp_min),
                stride: am.stride,
                vtype: u32::from(am.vtype),
                size: am.n as u32,
            };
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn emit_gpu_vp_draw_cmd(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mode: u32,
    raw_indices: &[u32],
    min_vtx: u32,
    attr_descs: [crate::GpuAttrDesc; 16],
    vp_hash: u64,
    const_len: usize,
    spv_clone: std::sync::Arc<Vec<u32>>,
    data_rollback: usize,
) -> bool {
    let first_index = rsx.gpu_indices.len() as u32;
    let topology = match mode {
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLES => {
            let n = (raw_indices.len() / 3) * 3;
            rsx.gpu_indices.extend_from_slice(&raw_indices[..n]);
            crate::GpuTopology::Triangles
        }
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_STRIP => {
            rsx.gpu_indices.extend_from_slice(raw_indices);
            crate::GpuTopology::TriangleStrip
        }
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_FAN => {
            let v0 = raw_indices[0];
            for i in 1..(raw_indices.len() - 1) {
                rsx.gpu_indices.push(v0);
                rsx.gpu_indices.push(raw_indices[i]);
                rsx.gpu_indices.push(raw_indices[i + 1]);
            }
            crate::GpuTopology::Triangles
        }
        crate::raster::CELL_GCM_PRIMITIVE_QUADS => {
            for q in raw_indices.chunks_exact(4) {
                rsx.gpu_indices.push(q[0]);
                rsx.gpu_indices.push(q[1]);
                rsx.gpu_indices.push(q[2]);
                rsx.gpu_indices.push(q[0]);
                rsx.gpu_indices.push(q[2]);
                rsx.gpu_indices.push(q[3]);
            }
            crate::GpuTopology::Triangles
        }
        _ => unreachable!(),
    };
    let index_count = (rsx.gpu_indices.len() as u32) - first_index;
    if index_count == 0 {
        rsx.gpu_data.truncate(data_rollback);
        return true;
    }

    let const_base = if const_len == 0 {
        0
    } else if rsx.gpu_consts_dirty || const_len > rsx.gpu_last_const_len {
        let base = rsx.gpu_consts.len() as u32;
        rsx.gpu_consts.extend_from_slice(&rsx.vp_consts[..const_len]);
        rsx.gpu_consts_dirty = false;
        rsx.gpu_last_const_base = base;
        rsx.gpu_last_const_len = const_len;
        base
    } else {
        rsx.gpu_last_const_base
    };

    if rsx.gpu_uploaded_shaders.insert(vp_hash) {
        rsx.gpu_pending_shaders.push((vp_hash, spv_clone));
    }

    let tex0 = rsx.textures[0];
    if !rsx.blend.enabled
        && tex0.enabled
        && tex0.offset != rsx.surface_color_offset
        && (rsx.hw_skipped_rts.contains(&tex0.offset)
            || rsx.hw_primary_rt == Some(tex0.offset))
    {
        rsx.gpu_data.truncate(data_rollback);
        rsx.gpu_indices.truncate(first_index as usize);
        return true;
    }
    rsx.hw_drawn_rts.insert(rsx.surface_color_offset);
    let tex_key = upload_hw_tex0(rsx, mem);
    let mask_tex_key = if rsx.textures[4].enabled && fp_uses_t4_mask(rsx, mem) {
        let tex4 = rsx.textures[4];
        upload_hw_tex(rsx, mem, &tex4)
    } else {
        None
    };

    let s_rgb = rsx.blend.sfactor & 0xFFFF;
    let d_rgb = rsx.blend.dfactor & 0xFFFF;
    let blend = if !rsx.blend.enabled {
        crate::HwBlendMode::Opaque
    } else if d_rgb == crate::raster::NV40_BLEND_ONE
        || (s_rgb == crate::raster::NV40_BLEND_ONE
            && d_rgb == crate::raster::NV40_BLEND_ONE_MINUS_SRC_COLOR)
    {
        crate::HwBlendMode::Additive
    } else {
        crate::HwBlendMode::Alpha
    };

    let scissor = if rsx.scissor.enabled {
        Some([rsx.scissor.x, rsx.scissor.y, rsx.scissor.w, rsx.scissor.h])
    } else {
        None
    };

    let draw_uniform_idx = rsx.gpu_uniforms.len() as u32;
    rsx.gpu_uniforms.push(crate::GpuDrawUniform {
        attrs: attr_descs,
        viewport_scale: rsx.viewport_scale,
        viewport_offset: rsx.viewport_offset,
        screen_and_flags: [rsx.surface_clip_w as f32, rsx.surface_clip_h as f32, 0.0, 0.0],
        const_base,
        min_vertex: min_vtx,
        vp_output_mask: rsx.vp_output_mask,
        _pad: 0,
    });

    rsx.stats.draw_calls += 1;
    rsx.stats.drawn_vertices += raw_indices.len() as u64;
    if trace_rsx_flip() == Some(rsx.stats.flip_count) {
        eprintln!(
            "[RSX-TRACE f={}] GPU-DRAW #{} rt=0x{:X} clip={}x{} idx={} tex0=({} 0x{:X} {}x{} fmt=0x{:X}) blend={:?} dt={} dw={} cm=0x{:X}",
            rsx.stats.flip_count,
            rsx.hw_draws.len(),
            rsx.surface_color_offset,
            rsx.surface_clip_w,
            rsx.surface_clip_h,
            index_count,
            tex0.enabled as u8,
            tex0.offset,
            tex0.width,
            tex0.height,
            tex0.format,
            blend,
            rsx.depth_test_enable as u8,
            rsx.depth_write_enable as u8,
            rsx.color_mask,
        );
    }
    rsx.hw_draws.push(crate::HwDrawCmd {
        kind: crate::HwDrawKind::GpuVp {
            vp_hash,
            draw_uniform_idx,
            first_index,
            index_count,
            topology,
        },
        tex_key,
        mask_tex_key,
        blend,
        scissor,
        depth_test: rsx.depth_test_enable,
        depth_write: rsx.depth_write_enable,
        depth_func: rsx.depth_func,
    });
    true
}

/// Fast GPU NV40 VP recorder for `NV4097_DRAW_ARRAYS`.
fn try_record_gpu_vp_arrays(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mode: u32,
    runs: &[(u32, u32)],
) -> bool {
    if hw_should_skip_draw(rsx) {
        return true;
    }
    let tex0 = rsx.textures[0];
    if !rsx.blend.enabled
        && tex0.enabled
        && tex0.width > 0
        && tex0.width * 2 == rsx.surface_clip_w
        && tex0.height * 2 == rsx.surface_clip_h
    {
        return true;
    }
    if !matches!(
        mode,
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLES
            | crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_STRIP
            | crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_FAN
            | crate::raster::CELL_GCM_PRIMITIVE_QUADS
    ) {
        return false;
    }
    let Some(decoded_vp) = ensure_decoded_vp(rsx) else {
        return false;
    };
    let Some(spv_arc) = decoded_vp.spirv() else {
        return false;
    };
    let vp_hash = decoded_vp.prog_hash();
    let inputs_mask = decoded_vp.inputs_mask() | (1 << 0) | (1 << 3) | (1 << 8);
    let const_len = decoded_vp.max_const_plus1();
    let spv_clone = std::sync::Arc::clone(spv_arc);

    let total_verts: usize = runs.iter().map(|&(_, c)| c.min(4096) as usize).sum();
    if total_verts < 3 {
        return true;
    }
    let mut prepared = [PreparedAttr {
        slot_idx: 0,
        base_addr: 0,
        stride: 0,
        vtype: 0,
        n: 0,
        byte_len: 0,
    }; 16];
    let n_attrs = prepare_attrs(rsx, &mut prepared);
    let attrs = &prepared[..n_attrs];
    if !attrs.iter().any(|a| a.slot_idx == 0) {
        return true;
    }

    let mut raw_indices = Vec::with_capacity(total_verts);
    let mut min_vtx = u32::MAX;
    let mut max_vtx = 0u32;
    for &(first, count) in runs {
        let n = count.min(4096);
        for i in 0..n {
            let v = first.wrapping_add(i);
            if v < min_vtx {
                min_vtx = v;
            }
            if v > max_vtx {
                max_vtx = v;
            }
            raw_indices.push(v);
        }
    }
    if raw_indices.len() < 3 || max_vtx.saturating_sub(min_vtx) > 65536 {
        return false;
    }

    let data_rollback = rsx.gpu_data.len();
    let mut attr_descs = [crate::GpuAttrDesc::default(); 16];
    let mut copy_ok = false;
    mem.with_batch_read_lock(|| {
        let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
        copy_ok = unsafe {
            copy_gpu_attrs_coalesced(
                attrs,
                inputs_mask,
                min_vtx,
                max_vtx,
                mem_base,
                pages_ptr,
                &mut rsx.gpu_data,
                &mut attr_descs,
            )
        };
    });
    if !copy_ok {
        rsx.gpu_data.truncate(data_rollback);
        return false;
    }
    emit_gpu_vp_draw_cmd(
        rsx,
        mem,
        mode,
        &raw_indices,
        min_vtx,
        attr_descs,
        vp_hash,
        const_len,
        spv_clone,
        data_rollback,
    )
}

/// Fast GPU NV40 VP draw recorder: copies coalesced raw big-endian vertex attribute spans + indices
/// into per-frame Vulkan SSBO staging buffers with ZERO CPU vertex shader execution!
fn try_record_gpu_vp_indexed(
    rsx: &mut RsxEngine,
    mem: &MemoryBus,
    mode: u32,
    runs: &[(u32, u32)],
) -> bool {
    if hw_should_skip_draw(rsx) {
        return true;
    }
    let tex0 = rsx.textures[0];
    if !rsx.blend.enabled
        && tex0.enabled
        && tex0.width > 0
        && tex0.width * 2 == rsx.surface_clip_w
        && tex0.height * 2 == rsx.surface_clip_h
    {
        return true;
    }
    if !matches!(
        mode,
        crate::raster::CELL_GCM_PRIMITIVE_TRIANGLES
            | crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_STRIP
            | crate::raster::CELL_GCM_PRIMITIVE_TRIANGLE_FAN
            | crate::raster::CELL_GCM_PRIMITIVE_QUADS
    ) {
        return false;
    }

    let Some(decoded_vp) = ensure_decoded_vp(rsx) else {
        return false;
    };
    let Some(spv_arc) = decoded_vp.spirv() else {
        return false;
    };
    let vp_hash = decoded_vp.prog_hash();
    let inputs_mask = decoded_vp.inputs_mask() | (1 << 0) | (1 << 3) | (1 << 8);
    let const_len = decoded_vp.max_const_plus1();
    let spv_clone = std::sync::Arc::clone(spv_arc);

    let base = rsx_loc_base(rsx, rsx.index_array_loc, rsx.index_array_offset);
    let Some(idx_base) = base.checked_add(rsx.index_array_offset) else {
        return false;
    };
    let total_indices: usize = runs.iter().map(|&(_, c)| c.min(4096) as usize).sum();
    if total_indices < 3 {
        return true;
    }

    let is_u16 = rsx.index_array_type == 1;
    let vtx_base_idx = rsx.vertex_base_index;
    let mut prepared = [PreparedAttr {
        slot_idx: 0,
        base_addr: 0,
        stride: 0,
        vtype: 0,
        n: 0,
        byte_len: 0,
    }; 16];
    let n_attrs = prepare_attrs(rsx, &mut prepared);
    let attrs = &prepared[..n_attrs];
    if !attrs.iter().any(|a| a.slot_idx == 0) {
        return true;
    }

    let data_rollback = rsx.gpu_data.len();
    let mut raw_indices = Vec::with_capacity(total_indices);
    let mut min_vtx = u32::MAX;
    let mut max_vtx = 0u32;

    let mut copy_ok = true;
    let mut attr_descs = [crate::GpuAttrDesc::default(); 16];

    mem.with_batch_read_lock(|| {
        let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
        for &(first, count) in runs {
            let n = count.min(4096);
            for i in 0..n {
                let idx_i = first.wrapping_add(i);
                let v_idx = if is_u16 {
                    let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(2)) else {
                        break;
                    };
                    if (a & 0xFFFF) <= 0xFFFE
                        && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0
                    {
                        u32::from(u16::from_be(unsafe {
                            mem_base.add(a as usize).cast::<u16>().read_unaligned()
                        }))
                    } else {
                        match mem.read_u16(a) {
                            Ok(v) => u32::from(v),
                            Err(_) => break,
                        }
                    }
                } else {
                    let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(4)) else {
                        break;
                    };
                    if (a & 0xFFFF) <= 0xFFFC
                        && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0
                    {
                        u32::from_be(unsafe {
                            mem_base.add(a as usize).cast::<u32>().read_unaligned()
                        })
                    } else {
                        match mem.read_u32(a) {
                            Ok(v) => v,
                            Err(_) => break,
                        }
                    }
                };
                let full_idx = v_idx.wrapping_add(vtx_base_idx);
                if full_idx < min_vtx {
                    min_vtx = full_idx;
                }
                if full_idx > max_vtx {
                    max_vtx = full_idx;
                }
                raw_indices.push(full_idx);
            }
        }

        if raw_indices.len() < 3 || max_vtx.saturating_sub(min_vtx) > 65536 {
            copy_ok = false;
            return;
        }

        copy_ok = unsafe {
            copy_gpu_attrs_coalesced(
                attrs,
                inputs_mask,
                min_vtx,
                max_vtx,
                mem_base,
                pages_ptr,
                &mut rsx.gpu_data,
                &mut attr_descs,
            )
        };
    });

    if !copy_ok {
        rsx.gpu_data.truncate(data_rollback);
        return false;
    }

    emit_gpu_vp_draw_cmd(
        rsx,
        mem,
        mode,
        &raw_indices,
        min_vtx,
        attr_descs,
        vp_hash,
        const_len,
        spv_clone,
        data_rollback,
    )
}

fn trace_rsx_flip() -> Option<u64> {
    static FLIP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FLIP.get_or_init(|| {
        std::env::var("CELLFORGE_TRACE_RSX_FLIP")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
    })
}

fn clear_surface_color(rsx: &mut RsxEngine, mem: &MemoryBus) {
    if trace_rsx_flip() == Some(rsx.stats.flip_count) {
        eprintln!(
            "[RSX-TRACE f={}] CLEAR color=0x{:08X} rt=0x{:X} clip={}x{} prev_draws={}",
            rsx.stats.flip_count,
            rsx.clear_color_argb,
            rsx.surface_color_offset,
            rsx.surface_clip_w,
            rsx.surface_clip_h,
            rsx.hw_draws.len()
        );
    }
    if rsx.hw_vulkan {
        if rsx.surface_clip_w >= 640 && rsx.surface_clip_h >= 480 {
            let rt = rsx.surface_color_offset;
            let skip_secondary_black_clear = !rsx.hw_draws.is_empty()
                && rsx.hw_primary_rt.is_some()
                && rsx.hw_primary_rt != Some(rt)
                && rsx.clear_color_argb == 0x0000_0000;
            if !skip_secondary_black_clear {
                rsx.hw_primary_rt = Some(rt);
                let [a, r, g, b] = rsx.clear_color_argb.to_be_bytes();
                rsx.hw_clear_color = [
                    f32::from(r) / 255.0,
                    f32::from(g) / 255.0,
                    f32::from(b) / 255.0,
                    f32::from(a) / 255.0,
                ];
                rsx.hw_vertices.clear();
                rsx.hw_draws.clear();
                rsx.hw_drawn_rts.clear();
                rsx.gpu_consts.clear();
                rsx.gpu_data.clear();
                rsx.gpu_indices.clear();
                rsx.gpu_uniforms.clear();
                rsx.gpu_consts_dirty = true;
                rsx.gpu_last_const_len = 0;
            }
            rsx.hw_drawn_rts.insert(rt);
        }
        return;
    }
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

fn f16_to_f32_slow(bits: u16) -> f32 {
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

#[inline(always)]
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: std::sync::OnceLock<Box<[f32; 65536]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; 65536].into_boxed_slice();
        for i in 0..65536 {
            v[i] = f16_to_f32_slow(i as u16);
        }
        v.try_into().unwrap()
    })
}

#[inline(always)]
fn f16_to_f32(bits: u16) -> f32 {
    f16_lut()[bits as usize]
}

fn ensure_decoded_vp(rsx: &mut RsxEngine) -> Option<std::sync::Arc<crate::vp::DecodedVp>> {
    if !rsx.vp_loaded {
        return None;
    }
    if rsx.vp_cache_dirty {
        rsx.vp_cache.fill(None);
        rsx.vp_cache_dirty = false;
    }
    let pc = rsx.vp_start_pc;
    if let Some(vp) = &rsx.vp_cache[pc] {
        return Some(std::sync::Arc::clone(vp));
    }
    let decoded = std::sync::Arc::new(crate::vp::DecodedVp::decode(&rsx.vp_program, pc));
    rsx.vp_cache[pc] = Some(std::sync::Arc::clone(&decoded));
    Some(decoded)
}

#[derive(Clone, Copy)]
struct PreparedAttr {
    slot_idx: usize,
    base_addr: u32,
    stride: u32,
    vtype: u8,
    n: usize,
    byte_len: u32,
}

fn prepare_attrs(rsx: &RsxEngine, out: &mut [PreparedAttr; 16]) -> usize {
    let mut count = 0usize;
    for i in 0..16 {
        let slot = rsx.vertex_arrays[i];
        if slot.size == 0 || slot.stride == 0 {
            continue;
        }
        let base = rsx_loc_base(rsx, slot.location, slot.offset);
        let Some(base_addr) = base
            .checked_add(slot.offset)
            .and_then(|x| x.checked_add(rsx.vertex_base_offset))
        else {
            continue;
        };
        let n = usize::from(slot.size.min(4));
        let elem_bytes: u32 = match slot.vtype {
            2 => 4,
            1 | 3 | 5 => 2,
            4 | 7 => 1,
            _ => continue,
        };
        out[count] = PreparedAttr {
            slot_idx: i,
            base_addr,
            stride: u32::from(slot.stride),
            vtype: slot.vtype,
            n,
            byte_len: elem_bytes * (n as u32),
        };
        count += 1;
    }
    count
}

/// Fast raw-pointer vertex attribute reader; caller MUST hold `mem.with_batch_read_lock`.
#[inline(always)]
unsafe fn read_prepared_attr_raw(
    attr: &PreparedAttr,
    vert_idx: u32,
    mem: &MemoryBus,
    mem_base: *const u8,
    pages_ptr: *const u8,
    f16_table: &[f32; 65536],
) -> Option<[f32; 4]> {
    let addr = attr.base_addr.checked_add(vert_idx.checked_mul(attr.stride)?)?;
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    let page_off = addr & 0xFFFF;
    if page_off <= 0x10000 - attr.byte_len && *pages_ptr.add((addr >> 16) as usize) != 0 {
        let p = mem_base.add(addr as usize);
        match attr.vtype {
            2 => {
                for i in 0..attr.n {
                    let raw = u32::from_be(p.add(i * 4).cast::<u32>().read_unaligned());
                    out[i] = f32::from_bits(raw);
                }
            }
            3 => {
                for i in 0..attr.n {
                    let raw = u16::from_be(p.add(i * 2).cast::<u16>().read_unaligned());
                    out[i] = f16_table[raw as usize];
                }
            }
            4 => {
                const INV255: f32 = 1.0 / 255.0;
                for i in 0..attr.n {
                    out[i] = f32::from(*p.add(i)) * INV255;
                }
            }
            1 => {
                const INV32767: f32 = 1.0 / 32767.0;
                for i in 0..attr.n {
                    let raw = u16::from_be(p.add(i * 2).cast::<u16>().read_unaligned()) as i16;
                    out[i] = f32::from(raw) * INV32767;
                }
            }
            5 => {
                for i in 0..attr.n {
                    let raw = u16::from_be(p.add(i * 2).cast::<u16>().read_unaligned()) as i16;
                    out[i] = f32::from(raw);
                }
            }
            7 => {
                for i in 0..attr.n {
                    out[i] = f32::from(*p.add(i));
                }
            }
            _ => return None,
        }
        return Some(out);
    }

    // Fallback for attributes crossing a 64 KiB page boundary
    match attr.vtype {
        2 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                *dst = f32::from_bits(mem.read_u32(addr.wrapping_add((i as u32) * 4)).ok()?);
            }
        }
        3 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                *dst = f16_table[mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()? as usize];
            }
        }
        4 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                *dst = f32::from(mem.read_u8(addr.wrapping_add(i as u32)).ok()?) / 255.0;
            }
        }
        1 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                let raw = mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()? as i16;
                *dst = f32::from(raw) / 32767.0;
            }
        }
        5 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                let raw = mem.read_u16(addr.wrapping_add((i as u32) * 2)).ok()? as i16;
                *dst = f32::from(raw);
            }
        }
        7 => {
            for (i, dst) in out.iter_mut().take(attr.n).enumerate() {
                *dst = f32::from(mem.read_u8(addr.wrapping_add(i as u32)).ok()?);
            }
        }
        _ => return None,
    }
    Some(out)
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
        .checked_add(rsx.vertex_base_offset)?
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

#[inline]
fn transform_vertex_with_vp(
    rsx: &RsxEngine,
    vp: Option<&crate::vp::DecodedVp>,
    inputs: &[[f32; 4]; 16],
) -> crate::raster::RsxVertex {
    if let Some(decoded) = vp {
        let out = decoded.execute(inputs, &rsx.vp_consts);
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
        let color = if out.color == [0.0; 4] && (rsx.vp_output_mask & 1) == 0 {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            out.color
        };
        return crate::raster::RsxVertex {
            pos,
            color,
            uv: out.uv,
            uv2: out.uv2,
            tex1: out.tex1,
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
    let uv2 = [inputs[8][2], inputs[8][3]];
    let tex1 = inputs[9];
    crate::raster::RsxVertex { pos, color, uv, uv2, tex1 }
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
        let color = if out.color == [0.0; 4] && (rsx.vp_output_mask & 1) == 0 {
            [1.0, 1.0, 1.0, 1.0]
        } else {
            out.color
        };
        return crate::raster::RsxVertex {
            pos,
            color,
            uv: out.uv,
            uv2: out.uv2,
            tex1: out.tex1,
        };
    }
    transform_vertex_with_vp(rsx, None, inputs)
}

#[allow(dead_code)]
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
    if mode == 0 || words.is_empty() || hw_should_skip_draw(rsx) {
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
    let decoded_vp = ensure_decoded_vp(rsx);
    let vp_ref = decoded_vp.as_deref();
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
        verts.push(transform_vertex_with_vp(rsx, vp_ref, &inputs));
    }
    rsx.stats.draw_calls += 1;
    rsx.stats.drawn_vertices += verts.len() as u64;
    if rsx.hw_vulkan {
        record_hw_draw(rsx, mem, mode, &verts);
    } else {
        ensure_active_fp(rsx, mem);
        crate::raster::draw_primitives(rsx, mem, mode, &verts);
    }
}

fn ensure_active_fp(rsx: &mut RsxEngine, mem: &MemoryBus) {
    let off = rsx.fp_program_offset;
    if off == 0 {
        rsx.active_fp = None;
        return;
    }
    let loc = rsx.fp_program_loc;
    let ctrl = rsx.fp_control;
    let base = rsx_loc_base(rsx, loc, off);
    let key = (loc, off, ctrl);
    let cur_w0 = mem.read_u32(base.wrapping_add(off)).ok();
    let cached = rsx
        .fp_cache
        .get(&key)
        .filter(|p| Some(p.first_word) == cur_w0)
        .cloned();
    if let Some(p) = cached {
        rsx.active_fp = Some(p);
    } else if let Some(p) = crate::fp::decode_fp(mem, base, off, ctrl) {
        if rsx.fp_cache.len() > 2048 {
            rsx.fp_cache.clear();
        }
        rsx.fp_cache.insert(key, p.clone());
        rsx.active_fp = Some(p);
    } else {
        rsx.active_fp = None;
    }
}

#[inline]
fn hw_should_skip_draw(rsx: &mut RsxEngine) -> bool {
    let skip = rsx.hw_vulkan
        && ((rsx.color_mask & 0x0101_0101) == 0
            || rsx.surface_clip_w < 640
            || rsx.surface_clip_h < 480);
    if skip {
        if (rsx.color_mask & 0x0101_0101) != 0 {
            rsx.hw_skipped_rts.insert(rsx.surface_color_offset);
        }
        if trace_rsx_flip() == Some(rsx.stats.flip_count) {
            eprintln!(
                "[RSX-TRACE f={}] SKIP-DRAW rt=0x{:X} clip={}x{} cm=0x{:X} dt={} dw={}",
                rsx.stats.flip_count,
                rsx.surface_color_offset,
                rsx.surface_clip_w,
                rsx.surface_clip_h,
                rsx.color_mask,
                rsx.depth_test_enable as u8,
                rsx.depth_write_enable as u8,
            );
        }
    }
    skip
}

#[inline(always)]
unsafe fn fetch_vertex_prepared(
    rsx: &RsxEngine,
    vp: Option<&crate::vp::DecodedVp>,
    mem: &MemoryBus,
    mem_base: *const u8,
    pages_ptr: *const u8,
    f16_table: &[f32; 65536],
    vert_idx: u32,
    attrs: &[PreparedAttr],
) -> Option<crate::raster::RsxVertex> {
    let mut inputs = [[0.0f32, 0.0, 0.0, 1.0]; 16];
    inputs[3] = [1.0, 1.0, 1.0, 1.0];
    let mut has_pos = false;
    for attr in attrs {
        if let Some(v) = read_prepared_attr_raw(attr, vert_idx, mem, mem_base, pages_ptr, f16_table) {
            inputs[attr.slot_idx] = v;
            if attr.slot_idx == 0 {
                has_pos = true;
            }
        }
    }
    if !has_pos {
        return None;
    }
    Some(transform_vertex_with_vp(rsx, vp, &inputs))
}

fn draw_vertex_arrays(rsx: &mut RsxEngine, mem: &MemoryBus, first: u32, count: u32) {
    let mode = rsx.begin_mode;
    if mode == 0 || count == 0 || hw_should_skip_draw(rsx) {
        return;
    }
    let decoded_vp = ensure_decoded_vp(rsx);
    let vp_ref = decoded_vp.as_deref();
    let mut prepared = [PreparedAttr {
        slot_idx: 0,
        base_addr: 0,
        stride: 0,
        vtype: 0,
        n: 0,
        byte_len: 0,
    }; 16];
    let n_attrs = prepare_attrs(rsx, &mut prepared);
    let attrs = &prepared[..n_attrs];
    let n = count.min(4096);
    rsx.immediate_verts.reserve(n as usize);
    let f16_table = f16_lut();
    mem.with_batch_read_lock(|| {
        let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
        for i in 0..n {
            if let Some(v) = unsafe {
                fetch_vertex_prepared(
                    rsx,
                    vp_ref,
                    mem,
                    mem_base,
                    pages_ptr,
                    f16_table,
                    first.wrapping_add(i),
                    attrs,
                )
            } {
                rsx.immediate_verts.push(v);
            }
        }
    });
}

#[derive(Clone, Copy)]
struct RawMemPtrs {
    mem_base: *const u8,
    pages_ptr: *const u8,
}
// SAFETY: Only constructed and used inside `mem.with_batch_read_lock`, which holds the
// read lock across the entire synchronous `rayon::par_chunks` execution.
unsafe impl Send for RawMemPtrs {}
unsafe impl Sync for RawMemPtrs {}

fn flush_indexed_runs(rsx: &mut RsxEngine, mem: &MemoryBus, runs: &[(u32, u32)]) {
    let decoded_vp = ensure_decoded_vp(rsx);
    let vp_ref = decoded_vp.as_deref();
    let mut prepared = [PreparedAttr {
        slot_idx: 0,
        base_addr: 0,
        stride: 0,
        vtype: 0,
        n: 0,
        byte_len: 0,
    }; 16];
    let n_attrs = prepare_attrs(rsx, &mut prepared);
    let attrs = &prepared[..n_attrs];
    let base = rsx_loc_base(rsx, rsx.index_array_loc, rsx.index_array_offset);
    let Some(idx_base) = base.checked_add(rsx.index_array_offset) else {
        return;
    };
    let total_indices: usize = runs.iter().map(|&(_, c)| c.min(4096) as usize).sum();
    if total_indices == 0 {
        return;
    }
    rsx.immediate_verts.reserve(total_indices);
    let f16_table = f16_lut();
    let is_u16 = rsx.index_array_type == 1;
    let vtx_base_idx = rsx.vertex_base_index;

    // Parallelize large indexed meshes across CPU cores with zero-alloc output slice
    if total_indices >= 512 && vp_ref.is_some() {
        use rayon::prelude::*;
        let mut indices = Vec::with_capacity(total_indices);
        mem.with_batch_read_lock(|| {
            let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
            for &(first, count) in runs {
                let n = count.min(4096);
                for i in 0..n {
                    let idx_i = first.wrapping_add(i);
                    let v_idx = if is_u16 {
                        let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(2)) else { break };
                        if (a & 0xFFFF) <= 0xFFFE && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0 {
                            u32::from(u16::from_be(unsafe {
                                mem_base.add(a as usize).cast::<u16>().read_unaligned()
                            }))
                        } else {
                            match mem.read_u16(a) {
                                Ok(v) => u32::from(v),
                                Err(_) => break,
                            }
                        }
                    } else {
                        let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(4)) else { break };
                        if (a & 0xFFFF) <= 0xFFFC && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0 {
                            u32::from_be(unsafe {
                                mem_base.add(a as usize).cast::<u32>().read_unaligned()
                            })
                        } else {
                            match mem.read_u32(a) {
                                Ok(v) => v,
                                Err(_) => break,
                            }
                        }
                    };
                    indices.push(v_idx.wrapping_add(vtx_base_idx));
                }
            }
            let ptrs = RawMemPtrs { mem_base, pages_ptr };
            let start_len = rsx.immediate_verts.len();
            let count_out = indices.len();
            rsx.immediate_verts
                .resize(start_len + count_out, crate::raster::RsxVertex::default());
            // Split borrows so rayon writes directly into the pre-allocated output slice
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    rsx.immediate_verts.as_mut_ptr().add(start_len),
                    count_out,
                )
            };
            let rsx_ref: &RsxEngine = &*rsx;
            out_slice
                .par_chunks_mut(64)
                .zip(indices.par_chunks(64))
                .for_each(|(dst_chunk, idx_chunk)| {
                    let p = ptrs;
                    let mut c_keys = [u32::MAX; 32];
                    let mut c_vals = [crate::raster::RsxVertex::default(); 32];
                    for (dst, &full_idx) in dst_chunk.iter_mut().zip(idx_chunk.iter()) {
                        let slot = (full_idx as usize) & 31;
                        if full_idx != u32::MAX && c_keys[slot] == full_idx {
                            *dst = c_vals[slot];
                            continue;
                        }
                        if let Some(v) = unsafe {
                            fetch_vertex_prepared(
                                rsx_ref,
                                vp_ref,
                                mem,
                                p.mem_base,
                                p.pages_ptr,
                                f16_table,
                                full_idx,
                                attrs,
                            )
                        } {
                            if full_idx != u32::MAX {
                                c_keys[slot] = full_idx;
                                c_vals[slot] = v;
                            }
                            *dst = v;
                        }
                    }
                });
        });
        return;
    }

    // Fast single-threaded path with persistent O(1) epoch-tagged vertex cache
    let epoch = rsx.vtx_cache_epoch;
    mem.with_batch_read_lock(|| {
        let (mem_base, pages_ptr, _) = mem.jit_raw_ptrs();
        for &(first, count) in runs {
            let n = count.min(4096);
            for i in 0..n {
                let idx_i = first.wrapping_add(i);
                let v_idx = if is_u16 {
                    let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(2)) else { break };
                    if (a & 0xFFFF) <= 0xFFFE && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0 {
                        u32::from(u16::from_be(unsafe {
                            mem_base.add(a as usize).cast::<u16>().read_unaligned()
                        }))
                    } else {
                        match mem.read_u16(a) {
                            Ok(v) => u32::from(v),
                            Err(_) => break,
                        }
                    }
                } else {
                    let Some(a) = idx_base.checked_add(idx_i.wrapping_mul(4)) else { break };
                    if (a & 0xFFFF) <= 0xFFFC && unsafe { *pages_ptr.add((a >> 16) as usize) } != 0 {
                        u32::from_be(unsafe {
                            mem_base.add(a as usize).cast::<u32>().read_unaligned()
                        })
                    } else {
                        match mem.read_u32(a) {
                            Ok(v) => v,
                            Err(_) => break,
                        }
                    }
                };
                let full_idx = v_idx.wrapping_add(vtx_base_idx);
                let slot = (full_idx as usize) & 255;
                if rsx.vtx_cache_gen[slot] == epoch && rsx.vtx_cache_keys[slot] == full_idx {
                    rsx.immediate_verts.push(rsx.vtx_cache_vals[slot]);
                    continue;
                }
                if let Some(v) = unsafe {
                    fetch_vertex_prepared(
                        rsx,
                        vp_ref,
                        mem,
                        mem_base,
                        pages_ptr,
                        f16_table,
                        full_idx,
                        attrs,
                    )
                } {
                    rsx.vtx_cache_gen[slot] = epoch;
                    rsx.vtx_cache_keys[slot] = full_idx;
                    rsx.vtx_cache_vals[slot] = v;
                    rsx.immediate_verts.push(v);
                }
            }
        }
    });
}
