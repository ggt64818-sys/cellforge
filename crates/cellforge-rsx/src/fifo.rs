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
pub const NV4097_SET_BEGIN_END: u32 = 0x1808;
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
        NV4097_SET_TEXTURE_OFFSET => {
            rsx.tex0.offset = arg;
        }
        NV4097_SET_TEXTURE_FORMAT => {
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
                crate::raster::draw_primitives(rsx, mem, mode, &verts);
                rsx.begin_mode = 0;
            } else {
                rsx.begin_mode = arg;
                rsx.immediate_verts.clear();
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
            // Real PS3 RSX hardware quirk: BACK_END_WRITE rotates the two 16-bit halfwords (LE + pair-swap)
            let val = arg.rotate_left(16);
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
