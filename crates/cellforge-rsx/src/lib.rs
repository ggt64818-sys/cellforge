pub mod fifo;
pub mod fp;
pub mod offscreen;
pub mod raster;
pub mod spirv;
pub mod texture;
pub mod vp;
pub mod vp_jit;
pub mod vp_spirv;
pub mod vulkan;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cellforge_memory::{MemoryBus, MemoryError};
use thiserror::Error;

pub const RSX_VRAM_BASE: u32 = 0xC000_0000;
pub const RSX_VRAM_APERTURE_SIZE: u32 = 256 * 1024 * 1024; // 256 MiB RSX VRAM aperture (0xC000_0000..0xD000_0000)
pub const RSX_VRAM_INITIAL_SIZE: u32 = 249 * 1024 * 1024; // 249 MiB real PS3 RSX local VRAM
pub const RSX_LABELS_ADDR: u32 = 0x2F91_0000;
pub const RSX_CTRL_ADDR: u32 = 0x2F92_0000;

#[derive(Debug, Error)]
pub enum RsxError {
    #[error("invalid display buffer id {0}")]
    InvalidBufferId(u32),
    #[error("display buffer {0} not configured")]
    BufferNotConfigured(u32),
    #[error("display buffer out of mapped VRAM bounds")]
    OutOfBounds,
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DisplayBuffer {
    pub offset: u32,
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
}

/// Hardware Vulkan RSX vertex (pos2 + uv0 + uv2 mask + rgba8).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HwVertex {
    pub pos: [f32; 2],
    pub uv: [f32; 2],
    pub uv2: [f32; 2],
    pub color: [u8; 4],
}

/// Cache key identifying a unique RSX texture in VRAM / Main RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HwTexKey {
    pub offset: u32,
    pub location: u8,
    pub format: u8,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub remap: u32,
    pub wrap_s: u8,
    pub wrap_t: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HwBlendMode {
    Opaque,
    Alpha,
    Additive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuTopology {
    Triangles,
    TriangleStrip,
}

/// 16-byte `std430` vertex attribute stream descriptor read by GPU NV40 VP SPIR-V shaders.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuAttrDesc {
    pub byte_offset: u32,
    pub stride: u32,
    pub vtype: u32,
    pub size: u32,
}

/// 320-byte `std430` per-draw uniform read by GPU NV40 VP SPIR-V shaders from `set 2, binding 2`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GpuDrawUniform {
    pub attrs: [GpuAttrDesc; 16],
    pub viewport_scale: [f32; 4],
    pub viewport_offset: [f32; 4],
    pub screen_and_flags: [f32; 4],
    pub const_base: u32,
    pub min_vertex: u32,
    pub vp_output_mask: u32,
    pub _pad: u32,
}

#[derive(Debug, Clone, Copy)]
pub enum HwDrawKind {
    Cpu {
        first_vertex: u32,
        vertex_count: u32,
    },
    GpuVp {
        vp_hash: u64,
        draw_uniform_idx: u32,
        first_index: u32,
        index_count: u32,
        topology: GpuTopology,
    },
}

#[derive(Debug, Clone)]
pub struct HwDrawCmd {
    pub kind: HwDrawKind,
    pub tex_key: Option<HwTexKey>,
    pub mask_tex_key: Option<HwTexKey>,
    pub blend: HwBlendMode,
    pub scissor: Option<[u32; 4]>,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_func: u32,
}

/// Complete hardware-accelerated RSX frame ready for direct Vulkan submission on the host GPU.
#[derive(Debug, Clone)]
pub struct HwFrame {
    pub width: u32,
    pub height: u32,
    pub clear_color: [f32; 4],
    pub vertices: Vec<HwVertex>,
    pub draws: Vec<HwDrawCmd>,
    pub new_textures: Vec<(HwTexKey, Vec<u8>)>,
    /// GPU NV40 VP SSBO payloads for `HwDrawKind::GpuVp` draws in this frame.
    pub gpu_consts: Vec<[f32; 4]>,
    pub gpu_data: Vec<u32>,
    pub gpu_indices: Vec<u32>,
    pub gpu_uniforms: Vec<GpuDrawUniform>,
    pub gpu_shaders: Vec<(u64, Arc<Vec<u32>>)>,
}

#[derive(Debug, Clone)]
pub struct PresentedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub flip_count: u64,
    pub hw_frame: Option<HwFrame>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RsxStats {
    pub flip_count: u64,
    pub fifo_commands: u64,
    pub draw_calls: u64,
    pub drawn_vertices: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct VertexArraySlot {
    pub offset: u32,
    pub location: u8, // 0 = Local VRAM, 1 = Main RAM IO
    pub stride: u8,
    pub size: u8,     // components 0..=4
    pub vtype: u8,    // 1=S1, 2=F32, 3=F16, 4=U8, 5=S32K, 6=CMP, 7=U8_RAW
}

pub struct RsxEngine {
    pub vram_initialized: bool,
    pub display_buffers: [Option<DisplayBuffer>; 8],
    pub flip_status: u32,
    pub latest_frame: Option<PresentedFrame>,
    pub stats: RsxStats,
    pub surface_clip_x: u32,
    pub surface_clip_y: u32,
    pub surface_clip_w: u32,
    pub surface_clip_h: u32,
    pub surface_color_offset: u32,
    pub surface_color_pitch: u32,
    pub clear_color_argb: u32,
    pub textures: [raster::RsxTextureUnit; 16],
    pub blend: raster::RsxBlendState,
    pub alpha_test: raster::RsxAlphaTest,
    pub color_mask: u32,
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub depth_func: u32,
    pub cull_face_enable: bool,
    pub scissor: raster::RsxScissor,
    pub surface_color_format: u8,
    pub begin_mode: u32,
    pub cur_vertex: raster::RsxVertex,
    pub cur_attr_idx: usize,
    pub cur_attr_comp: usize,
    pub immediate_verts: Vec<raster::RsxVertex>,
    pub io_base: u32,
    pub semaphore_offset: u32,
    pub vertex_arrays: [VertexArraySlot; 16],
    pub index_array_offset: u32,
    pub index_array_loc: u8,
    pub index_array_type: u8,
    pub vertex_base_offset: u32,
    pub vertex_base_index: u32,
    pub blend_equation: u32,
    pub viewport_offset: [f32; 4],
    pub viewport_scale: [f32; 4],
    pub vp_program: Box<[[u32; 4]; vp::VP_MAX_INSNS]>,
    pub vp_load_idx: usize,
    pub vp_load_word: usize,
    pub vp_start_pc: usize,
    pub vp_loaded: bool,
    pub vp_consts: Box<[[f32; 4]; vp::VP_MAX_CONSTS]>,
    pub vp_const_idx: usize,
    pub vp_const_comp: usize,
    pub vp_cache: Box<[Option<std::sync::Arc<vp::DecodedVp>>]>,
    pub vp_cache_dirty: bool,
    pub vtx_cache_keys: Box<[u32; 256]>,
    pub vtx_cache_gen: Box<[u32; 256]>,
    pub vtx_cache_vals: Box<[raster::RsxVertex; 256]>,
    pub vtx_cache_epoch: u32,
    pub pending_index_runs: Vec<(u32, u32)>,
    pub pending_array_runs: Vec<(u32, u32)>,
    pub inline_words: Vec<u32>,
    pub fp_program_offset: u32,
    pub fp_program_loc: u8,
    pub fp_control: u32,
    pub shader_window: u32,
    pub vp_output_mask: u32,
    pub fp_cache: HashMap<(u8, u32, u32), fp::FpProgram>,
    pub active_fp: Option<fp::FpProgram>,
    // NV0039 Memory-to-Memory DMA transfer state (cellGcmSetTransferData)
    pub dma_in_loc: u8,
    pub dma_out_loc: u8,
    pub dma_offset_in: u32,
    pub dma_offset_out: u32,
    pub dma_pitch_in: u32,
    pub dma_pitch_out: u32,
    pub dma_line_len: u32,
    pub dma_line_count: u32,
    pub dma_transfers: u64,
    // NV3062 (Context Surfaces 2D, subch 3) + NV3089 (Scaled Image blit, subch 6)
    pub blit_dst_loc: u8,
    pub blit_dst_fmt: u32,
    pub blit_dst_pitch: u32,
    pub blit_dst_offset: u32,
    pub blit_src_loc: u8,
    pub blit_src_fmt: u32,
    pub blit_clip_x: u32,
    pub blit_clip_y: u32,
    pub blit_clip_w: u32,
    pub blit_clip_h: u32,
    pub blit_out_x: u32,
    pub blit_out_y: u32,
    pub blit_out_w: u32,
    pub blit_out_h: u32,
    pub blit_ds_dx: u32,
    pub blit_dt_dy: u32,
    pub blit_in_w: u32,
    pub blit_in_h: u32,
    pub blit_in_pitch: u32,
    pub blit_in_offset: u32,
    pub blit_count: u64,
    pub method_counts: HashMap<u32, u64>,
    pub last_frame_methods: HashMap<u32, u64>,
    pub unhandled_methods: HashMap<u32, u64>,
    pub collect_method_stats: bool,
    pub cached_fp_t4: Option<(u8, u32, u32, bool)>,
    pub last_flip_time: Option<std::time::Instant>,
    pub last_flip_draws: u64,
    pub last_flip_fps: f32,
    pub prof_raster_ns: u64,
    pub prof_blit_ns: u64,
    pub prof_vp_ns: u64,
    // Hardware Vulkan RSX command recorder (active in windowed GPU mode)
    pub hw_vulkan: bool,
    pub gpu_vp_disabled: bool,
    pub hw_clear_color: [f32; 4],
    pub hw_vertices: Vec<HwVertex>,
    pub hw_draws: Vec<HwDrawCmd>,
    pub hw_drawn_rts: HashSet<u32>,
    pub hw_skipped_rts: HashSet<u32>,
    pub hw_primary_rt: Option<u32>,
    pub hw_uploaded_textures: HashSet<HwTexKey>,
    pub hw_pending_textures: Vec<(HwTexKey, Vec<u8>)>,
    // Per-frame GPU NV40 VP SSBO staging buffers
    pub gpu_consts: Vec<[f32; 4]>,
    pub gpu_data: Vec<u32>,
    pub gpu_indices: Vec<u32>,
    pub gpu_uniforms: Vec<GpuDrawUniform>,
    pub gpu_uploaded_shaders: HashSet<u64>,
    pub gpu_pending_shaders: Vec<(u64, Arc<Vec<u32>>)>,
    pub gpu_consts_dirty: bool,
    pub gpu_last_const_base: u32,
    pub gpu_last_const_len: usize,
    pub pending_user_commands: std::collections::VecDeque<u32>,
}

impl Default for RsxEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RsxEngine {
    pub fn new() -> Self {
        Self {
            vram_initialized: false,
            display_buffers: [None; 8],
            flip_status: 0,
            latest_frame: None,
            stats: RsxStats::default(),
            surface_clip_x: 0,
            surface_clip_y: 0,
            surface_clip_w: 0,
            surface_clip_h: 0,
            surface_color_offset: 0,
            surface_color_pitch: 0,
            clear_color_argb: 0xFF00_0000,
            textures: [raster::RsxTextureUnit::default(); 16],
            blend: raster::RsxBlendState::default(),
            alpha_test: raster::RsxAlphaTest::default(),
            color_mask: 0x0101_0101, // All ARGB channels writable
            depth_test_enable: false,
            depth_write_enable: true,
            depth_func: 0x0203, // GL_LEQUAL
            cull_face_enable: false,
            scissor: raster::RsxScissor::default(),
            surface_color_format: 8, // CELL_GCM_SURFACE_A8R8G8B8
            begin_mode: 0,
            cur_vertex: raster::RsxVertex::default(),
            cur_attr_idx: 0,
            cur_attr_comp: 0,
            immediate_verts: Vec::new(),
            io_base: 0,
            semaphore_offset: 0,
            vertex_arrays: [VertexArraySlot::default(); 16],
            index_array_offset: 0,
            index_array_loc: 0,
            index_array_type: 1,
            vertex_base_offset: 0,
            vertex_base_index: 0,
            blend_equation: 0x8006_8006, // FUNC_ADD for both RGB and Alpha
            viewport_offset: [640.0, 360.0, 0.5, 0.0],
            viewport_scale: [640.0, -360.0, 0.5, 1.0],
            vp_program: Box::new([[0u32; 4]; vp::VP_MAX_INSNS]),
            vp_load_idx: 0,
            vp_load_word: 0,
            vp_start_pc: 0,
            vp_loaded: false,
            vp_consts: Box::new([[0.0f32; 4]; vp::VP_MAX_CONSTS]),
            vp_const_idx: 0,
            vp_const_comp: 0,
            vp_cache: vec![None; vp::VP_MAX_INSNS].into_boxed_slice(),
            vp_cache_dirty: false,
            vtx_cache_keys: Box::new([u32::MAX; 256]),
            vtx_cache_gen: Box::new([0; 256]),
            vtx_cache_vals: Box::new([raster::RsxVertex::default(); 256]),
            vtx_cache_epoch: 1,
            pending_index_runs: Vec::new(),
            pending_array_runs: Vec::new(),
            inline_words: Vec::new(),
            fp_program_offset: 0,
            fp_program_loc: 0,
            fp_control: 0,
            shader_window: 0x1000, // CELL_GCM_WINDOW_ORIGIN_BOTTOM by default
            vp_output_mask: 0x003F_FFFF,
            fp_cache: HashMap::new(),
            active_fp: None,
            dma_in_loc: 0,
            dma_out_loc: 0,
            dma_offset_in: 0,
            dma_offset_out: 0,
            dma_pitch_in: 0,
            dma_pitch_out: 0,
            dma_line_len: 0,
            dma_line_count: 0,
            dma_transfers: 0,
            blit_dst_loc: 0,
            blit_dst_fmt: 10,
            blit_dst_pitch: 0,
            blit_dst_offset: 0,
            blit_src_loc: 0,
            blit_src_fmt: 3,
            blit_clip_x: 0,
            blit_clip_y: 0,
            blit_clip_w: 0,
            blit_clip_h: 0,
            blit_out_x: 0,
            blit_out_y: 0,
            blit_out_w: 0,
            blit_out_h: 0,
            blit_ds_dx: 0x0010_0000,
            blit_dt_dy: 0x0010_0000,
            blit_in_w: 0,
            blit_in_h: 0,
            blit_in_pitch: 0,
            blit_in_offset: 0,
            blit_count: 0,
            method_counts: HashMap::new(),
            last_frame_methods: HashMap::new(),
            unhandled_methods: HashMap::new(),
            collect_method_stats: std::env::var_os("CELLFORGE_RSX_STATS").is_some(),
            cached_fp_t4: None,
            last_flip_time: None,
            last_flip_draws: 0,
            last_flip_fps: 0.0,
            prof_raster_ns: 0,
            prof_blit_ns: 0,
            prof_vp_ns: 0,
            hw_vulkan: false,
            gpu_vp_disabled: std::env::var_os("CELLFORGE_NO_GPU_VP").is_some(),
            hw_clear_color: [0.0, 0.0, 0.0, 1.0],
            hw_vertices: Vec::new(),
            hw_draws: Vec::new(),
            hw_drawn_rts: HashSet::new(),
            hw_skipped_rts: HashSet::new(),
            hw_primary_rt: None,
            hw_uploaded_textures: HashSet::new(),
            hw_pending_textures: Vec::new(),
            gpu_consts: Vec::new(),
            gpu_data: Vec::new(),
            gpu_indices: Vec::new(),
            gpu_uniforms: Vec::new(),
            gpu_uploaded_shaders: HashSet::new(),
            gpu_pending_shaders: Vec::new(),
            gpu_consts_dirty: true,
            gpu_last_const_base: 0,
            gpu_last_const_len: 0,
            pending_user_commands: std::collections::VecDeque::new(),
        }
    }

    pub fn init_vram(&mut self, mem: &MemoryBus) -> Result<(), RsxError> {
        if !self.vram_initialized {
            if !mem.is_mapped(RSX_VRAM_BASE, RSX_VRAM_INITIAL_SIZE) {
                mem.map_region(RSX_VRAM_BASE, RSX_VRAM_INITIAL_SIZE)?;
            }
            self.vram_initialized = true;
        }
        Ok(())
    }

    pub fn set_display_buffer(&mut self, id: u32, buf: DisplayBuffer) -> Result<(), RsxError> {
        let slot = self
            .display_buffers
            .get_mut(id as usize)
            .ok_or(RsxError::InvalidBufferId(id))?;
        *slot = Some(buf);
        Ok(())
    }

    pub fn process_fifo(&mut self, mem: &MemoryBus, get: u32, put: u32, max_cmds: usize) -> u32 {
        fifo::process_fifo(self, mem, get, put, max_cmds)
    }

    /// Reads the selected PS3 ARGB8 display buffer from RSX VRAM and converts it to RGBA8 for Vulkan.
    pub fn flip(&mut self, mem: &MemoryBus, buffer_id: u32) -> Result<(), RsxError> {
        let buf = self
            .display_buffers
            .get(buffer_id as usize)
            .copied()
            .flatten()
            .ok_or(RsxError::BufferNotConfigured(buffer_id))?;

        if buf.width == 0
            || buf.height == 0
            || buf.width > 3840
            || buf.height > 2160
            || buf.pitch < buf.width.saturating_mul(4)
        {
            return Err(RsxError::OutOfBounds);
        }

        let total_bytes = u64::from(buf.pitch).saturating_mul(u64::from(buf.height));
        let end_vram_off = u64::from(buf.offset).saturating_add(total_bytes);
        if end_vram_off > u64::from(RSX_VRAM_APERTURE_SIZE) {
            return Err(RsxError::OutOfBounds);
        }
        let start_u32 = RSX_VRAM_BASE + buf.offset;
        if !mem.is_mapped(start_u32, total_bytes as u32) {
            return Err(RsxError::OutOfBounds);
        }

        let flip_t0 = std::time::Instant::now();
        let mut emit_frame = true;
        let (rgba, hw_frame) = if self.hw_vulkan && !self.hw_draws.is_empty() {
            let hw = HwFrame {
                width: buf.width,
                height: buf.height,
                clear_color: self.hw_clear_color,
                vertices: std::mem::replace(&mut self.hw_vertices, Vec::with_capacity(4096)),
                draws: std::mem::replace(&mut self.hw_draws, Vec::with_capacity(512)),
                new_textures: std::mem::take(&mut self.hw_pending_textures),
                gpu_consts: std::mem::replace(&mut self.gpu_consts, Vec::with_capacity(8192)),
                gpu_data: std::mem::replace(&mut self.gpu_data, Vec::with_capacity(262_144)),
                gpu_indices: std::mem::replace(&mut self.gpu_indices, Vec::with_capacity(131_072)),
                gpu_uniforms: std::mem::replace(&mut self.gpu_uniforms, Vec::with_capacity(512)),
                gpu_shaders: std::mem::take(&mut self.gpu_pending_shaders),
            };
            self.gpu_consts_dirty = true;
            self.gpu_last_const_len = 0;
            self.hw_drawn_rts.clear();
            self.hw_skipped_rts.clear();
            self.hw_primary_rt = None;
            (Vec::new(), Some(hw))
        } else if self.hw_vulkan && !self.hw_uploaded_textures.is_empty() {
            // Hardware Vulkan is active, and this flip landed on a FIFO wrap with 0 new draws:
            // keep the previous presented frame on screen instead of flashing an empty CPU VRAM buffer!
            self.hw_drawn_rts.clear();
            self.hw_skipped_rts.clear();
            self.hw_primary_rt = None;
            emit_frame = false;
            (Vec::new(), None)
        } else {
            // Clear any unused hw buffers when falling back to software scanout (e.g. boot screen)
            self.hw_vertices.clear();
            self.hw_draws.clear();
            self.gpu_consts.clear();
            self.gpu_data.clear();
            self.gpu_indices.clear();
            self.gpu_uniforms.clear();
            self.gpu_consts_dirty = true;
            self.gpu_last_const_len = 0;
            self.hw_drawn_rts.clear();
            self.hw_skipped_rts.clear();
            self.hw_primary_rt = None;
            let mut rgba = vec![0u8; (buf.width as usize) * (buf.height as usize) * 4];
            let w_usize = buf.width as usize;
            let pitch_usize = buf.pitch as usize;
            mem.with_mapped_atomic(start_u32, total_bytes as u32, |src| {
                use rayon::prelude::*;
                use std::sync::atomic::Ordering;
                rgba.par_chunks_exact_mut(w_usize * 4)
                    .enumerate()
                    .for_each(|(y, dst_row)| {
                        let row_off = y * pitch_usize;
                        for x in 0..w_usize {
                            let s = row_off + (x << 2);
                            let d = x << 2;
                            dst_row[d] = src[s + 1].load(Ordering::Relaxed); // R
                            dst_row[d + 1] = src[s + 2].load(Ordering::Relaxed); // G
                            dst_row[d + 2] = src[s + 3].load(Ordering::Relaxed); // B
                            dst_row[d + 3] = 0xFF; // Opaque display scanout
                        }
                    });
            })?;
            (rgba, None)
        };
        let flip_elapsed_ms = flip_t0.elapsed().as_secs_f64() * 1000.0;

        let now = std::time::Instant::now();
        let dt_ms = self
            .last_flip_time
            .map(|t| now.duration_since(t).as_secs_f32() * 1000.0)
            .unwrap_or(16.67);
        self.last_flip_time = Some(now);
        let inst_fps = if dt_ms > 0.01 { 1000.0 / dt_ms } else { 0.0 };
        self.last_flip_fps = if self.last_flip_fps == 0.0 {
            inst_fps
        } else {
            self.last_flip_fps * 0.7 + inst_fps * 0.3
        };
        let frame_draws = self.stats.draw_calls.saturating_sub(self.last_flip_draws);
        self.last_flip_draws = self.stats.draw_calls;

        self.stats.flip_count += 1;
        self.flip_status = 0;
        self.last_frame_methods = std::mem::take(&mut self.method_counts);
        static CAPTURE_CFG: std::sync::OnceLock<Option<(String, u64, u64)>> =
            std::sync::OnceLock::new();
        if let Some((dir, start, count)) = CAPTURE_CFG.get_or_init(|| {
            let val = std::env::var("CELLFORGE_CAPTURE").ok()?;
            let mut parts = val.rsplitn(3, ':');
            let count = parts.next()?.parse::<u64>().ok()?;
            let start = parts.next()?.parse::<u64>().ok()?;
            let dir = parts.next()?.to_owned();
            let _ = std::fs::create_dir_all(&dir);
            Some((dir, start, count))
        }) {
            let f = self.stats.flip_count;
            if f >= *start && f < start.saturating_add(*count) {
                let mut stamped = rgba.clone();
                let label = format!(
                    "F{} {:.1}FPS D{} B{}",
                    f, self.last_flip_fps, frame_draws, buffer_id
                );
                draw_osd_banner(&mut stamped, buf.width as usize, buf.height as usize, &label);
                let mut out = format!("P6\n{} {}\n255\n", buf.width, buf.height).into_bytes();
                out.reserve((buf.width as usize) * (buf.height as usize) * 3);
                for px in stamped.chunks_exact(4) {
                    out.extend_from_slice(&px[0..3]);
                }
                let path = format!("{dir}/frame_{f:05}.ppm");
                let _ = std::fs::write(&path, out);
                eprintln!(
                    "[CAP flip={} fps={:.1} inst_fps={:.1} dt_ms={:.1} (raster={:.1}ms blit={:.1}ms vp={:.1}ms flip={:.1}ms) draws={} buf={} off=0x{:X}]",
                    f,
                    self.last_flip_fps,
                    inst_fps,
                    dt_ms,
                    self.prof_raster_ns as f64 / 1e6,
                    self.prof_blit_ns as f64 / 1e6,
                    self.prof_vp_ns as f64 / 1e6,
                    flip_elapsed_ms,
                    frame_draws,
                    buffer_id,
                    buf.offset
                );
            }
        }
        static BENCH_MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*BENCH_MODE.get_or_init(|| std::env::var_os("CELLFORGE_BENCH").is_some()) {
            self.prof_raster_ns = 0;
            self.prof_blit_ns = 0;
            self.prof_vp_ns = 0;
        }
        static SAVE_PPM: std::sync::OnceLock<Option<(u64, String)>> = std::sync::OnceLock::new();
        if let Some((target_flip, path)) = SAVE_PPM.get_or_init(|| {
            let val = std::env::var("CELLFORGE_SAVE_PPM").ok()?;
            let (f, p) = val.split_once(':')?;
            Some((f.parse::<u64>().ok()?, p.to_owned()))
        }) {
            if self.stats.flip_count == *target_flip {
                let mut out = format!("P6\n{} {}\n255\n", buf.width, buf.height).into_bytes();
                out.reserve((buf.width as usize) * (buf.height as usize) * 3);
                for px in rgba.chunks_exact(4) {
                    out.extend_from_slice(&px[0..3]);
                }
                let _ = std::fs::write(path, out);
                let mut top: Vec<(u32, u64)> = self.unhandled_methods.iter().map(|(&k, &v)| (k, v)).collect();
                top.sort_by(|a, b| b.1.cmp(&a.1));
                let top_hex: Vec<String> = top.iter().take(30).map(|(k, v)| format!("0x{k:04X}:{v}")).collect();
                eprintln!("[UNHANDLED_METHODS flip={} dma_xfers={} blits={}] {}", self.stats.flip_count, self.dma_transfers, self.blit_count, top_hex.join(" "));
                let mut sub: Vec<(u32, u64)> = self.unhandled_methods.iter().filter(|(&k, _)| k >= 0x2000).map(|(&k, &v)| (k, v)).collect();
                sub.sort_by_key(|&(k, _)| k);
                let sub_hex: Vec<String> = sub.iter().map(|(k, v)| format!("0x{k:04X}:{v}")).collect();
                eprintln!("[UNHANDLED_SUBCH flip={}] {}", self.stats.flip_count, sub_hex.join(" "));
            }
        }
        if emit_frame {
            self.latest_frame = Some(PresentedFrame {
                width: buf.width,
                height: buf.height,
                rgba,
                flip_count: self.stats.flip_count,
                hw_frame,
            });
        }
        Ok(())
    }

    pub fn take_latest_frame(&mut self) -> Option<PresentedFrame> {
        self.latest_frame.take()
    }
}

/// Draws a tiny 3x5 pixel bitmap OSD label (scaled 3x) in the top-left corner of an RGBA buffer.
fn draw_osd_banner(rgba: &mut [u8], w: usize, h: usize, text: &str) {
    let scale = 3usize;
    let pad = 6usize;
    let bw = (text.len() * 4 * scale + pad * 2).min(w);
    let bh = (5 * scale + pad * 2).min(h);
    for y in 0..bh {
        for x in 0..bw {
            let i = (y * w + x) * 4;
            rgba[i] = rgba[i] / 4;
            rgba[i + 1] = rgba[i + 1] / 4;
            rgba[i + 2] = rgba[i + 2] / 4;
            rgba[i + 3] = 255;
        }
    }
    for (ci, ch) in text.bytes().enumerate() {
        let glyph: [u8; 5] = match ch {
            b'0' => [0b111, 0b101, 0b101, 0b101, 0b111],
            b'1' => [0b010, 0b110, 0b010, 0b010, 0b111],
            b'2' => [0b111, 0b001, 0b111, 0b100, 0b111],
            b'3' => [0b111, 0b001, 0b111, 0b001, 0b111],
            b'4' => [0b101, 0b101, 0b111, 0b001, 0b001],
            b'5' => [0b111, 0b100, 0b111, 0b001, 0b111],
            b'6' => [0b111, 0b100, 0b111, 0b101, 0b111],
            b'7' => [0b111, 0b001, 0b010, 0b010, 0b010],
            b'8' => [0b111, 0b101, 0b111, 0b101, 0b111],
            b'9' => [0b111, 0b101, 0b111, 0b001, 0b111],
            b'F' => [0b111, 0b100, 0b110, 0b100, 0b100],
            b'P' => [0b111, 0b101, 0b111, 0b100, 0b100],
            b'S' => [0b111, 0b100, 0b111, 0b001, 0b111],
            b'D' => [0b110, 0b101, 0b101, 0b101, 0b110],
            b'B' => [0b110, 0b101, 0b110, 0b101, 0b110],
            b'.' => [0b000, 0b000, 0b000, 0b000, 0b010],
            _ => [0, 0, 0, 0, 0],
        };
        let ox = pad + ci * 4 * scale;
        for (gy, &row) in glyph.iter().enumerate() {
            for gx in 0..3 {
                if ((row >> (2 - gx)) & 1) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = ox + gx * scale + sx;
                            let py = pad + gy * scale + sy;
                            if px < w && py < h {
                                let i = (py * w + px) * 4;
                                rgba[i] = 255;
                                rgba[i + 1] = 240;
                                rgba[i + 2] = 60;
                                rgba[i + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rsx_fifo_clear_and_flip_rgba_conversion() {
        let mem = MemoryBus::new().unwrap();
        let mut rsx = RsxEngine::new();
        rsx.init_vram(&mem).unwrap();

        let fb_off: u32 = 0x0010_0000;
        rsx.set_display_buffer(
            0,
            DisplayBuffer {
                offset: fb_off,
                pitch: 64 * 4,
                width: 64,
                height: 32,
            },
        )
        .unwrap();

        // Build NV40 FIFO at 0xC001_0000: set surface offset, pitch, clip, clear color (0xFF112233), clear!
        let fifo_base = RSX_VRAM_BASE + 0x0001_0000;
        let cmds: [u32; 12] = [
            (1 << 18) | fifo::NV4097_SET_SURFACE_COLOR_AOFFSET,
            fb_off,
            (1 << 18) | fifo::NV4097_SET_SURFACE_COLOR_APITCH,
            64 * 4,
            (1 << 18) | fifo::NV4097_SET_SURFACE_CLIP_HORIZONTAL,
            64 << 16,
            (1 << 18) | fifo::NV4097_SET_SURFACE_CLIP_VERTICAL,
            32 << 16,
            (1 << 18) | fifo::NV4097_SET_COLOR_CLEAR_VALUE,
            0xFF11_2233,
            (1 << 18) | fifo::NV4097_CLEAR_SURFACE,
            0xF0,
        ];
        for (i, w) in cmds.iter().enumerate() {
            mem.write_u32(fifo_base + (i as u32) * 4, *w).unwrap();
        }
        let end_get = rsx.process_fifo(&mem, fifo_base, fifo_base + (cmds.len() as u32) * 4, 100);
        assert_eq!(end_get, fifo_base + (cmds.len() as u32) * 4);

        rsx.flip(&mem, 0).unwrap();
        let frame = rsx.take_latest_frame().unwrap();
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 32);
        assert_eq!(&frame.rgba[0..4], &[0x11, 0x22, 0x33, 0xFF]);
    }

    #[test]
    fn test_rsx_fifo_handles_out_of_bounds_and_loop_guard() {
        let mem = MemoryBus::new().unwrap();
        let mut rsx = RsxEngine::new();
        rsx.init_vram(&mem).unwrap();
        // Self-jump FIFO packet at 0xC001_0000 -> must terminate at max_cmds
        let fifo_base = RSX_VRAM_BASE + 0x0001_0000;
        mem.write_u32(fifo_base, 0x2000_0000 | 0x0001_0000).unwrap();
        rsx.process_fifo(&mem, fifo_base, fifo_base + 4, 32);
        assert_eq!(rsx.stats.fifo_commands, 32);
    }

    #[test]
    fn test_rsx_flip_rejects_out_of_bounds_display_buffer() {
        let mem = MemoryBus::new().unwrap();
        let mut rsx = RsxEngine::new();
        rsx.init_vram(&mem).unwrap();
        rsx.set_display_buffer(
            0,
            DisplayBuffer {
                offset: 0x0FD0_0000, // unmapped (only 249 MiB mapped)
                pitch: 1280 * 4,
                width: 1280,
                height: 720,
            },
        )
        .unwrap();
        assert!(matches!(rsx.flip(&mem, 0), Err(RsxError::OutOfBounds)));
        // Offset reaching into PPU stack (0xD000_0000) must also be rejected even if mapped!
        mem.map_region(0xD000_0000, cellforge_memory::PAGE_SIZE)
            .unwrap();
        rsx.set_display_buffer(
            1,
            DisplayBuffer {
                offset: 0x1000_0000,
                pitch: 64 * 4,
                width: 64,
                height: 16,
            },
        )
        .unwrap();
        assert!(matches!(rsx.flip(&mem, 1), Err(RsxError::OutOfBounds)));
    }

    #[test]
    fn test_spirv_modules_have_valid_headers_and_structure() {
        for spv in [
            spirv::build_blit_vert_spv(),
            spirv::build_blit_frag_spv(),
            spirv::build_egui_vert_spv(),
            spirv::build_egui_frag_spv(),
            spirv::build_rsx_hw_vert_spv(),
            spirv::build_rsx_hw_frag_spv(),
        ] {
            spirv::validate_spv_structure(&spv).unwrap();
        }
    }

    #[test]
    fn test_rsx_textured_alpha_blended_quad_rasterization() {
        let mem = MemoryBus::new().unwrap();
        let mut rsx = RsxEngine::new();
        rsx.init_vram(&mem).unwrap();

        let fb_off = 0x0010_0000;
        let tex_off = 0x0020_0000;
        // 2x2 texture filled with 50% alpha red (0x80FF_0000)
        for i in 0..4u32 {
            mem.write_u32(RSX_VRAM_BASE + tex_off + i * 4, 0x80FF_0000)
                .unwrap();
        }

        rsx.surface_color_offset = fb_off;
        rsx.surface_color_pitch = 32 * 4;
        rsx.surface_clip_w = 32;
        rsx.surface_clip_h = 32;
        rsx.clear_color_argb = 0xFF00_00FF; // solid blue background
        // Clear via FIFO
        let fifo_base = RSX_VRAM_BASE + 0x0001_0000;
        mem.write_u32(fifo_base, (1 << 18) | fifo::NV4097_CLEAR_SURFACE)
            .unwrap();
        mem.write_u32(fifo_base + 4, 0xF0).unwrap();
        rsx.process_fifo(&mem, fifo_base, fifo_base + 8, 16);

        // Configure texture + alpha blend and draw 10x10 quad at (4,4)..(14,14)
        rsx.textures[0] = raster::RsxTextureUnit {
            enabled: true,
            offset: tex_off,
            location: 0,
            format: texture::CELL_GCM_TEXTURE_A8R8G8B8,
            width: 2,
            height: 2,
            pitch: 8,
            ..Default::default()
        };
        rsx.blend.enabled = true;
        let verts = [
            raster::RsxVertex { pos: [4.0, 4.0, 0.0, 1.0], color: [1.0; 4], uv: [0.0, 0.0], ..Default::default() },
            raster::RsxVertex { pos: [14.0, 4.0, 0.0, 1.0], color: [1.0; 4], uv: [1.0, 0.0], ..Default::default() },
            raster::RsxVertex { pos: [14.0, 14.0, 0.0, 1.0], color: [1.0; 4], uv: [1.0, 1.0], ..Default::default() },
            raster::RsxVertex { pos: [4.0, 14.0, 0.0, 1.0], color: [1.0; 4], uv: [0.0, 1.0], ..Default::default() },
        ];
        raster::draw_primitives(&rsx, &mem, raster::CELL_GCM_PRIMITIVE_QUADS, &verts);

        // Outside quad (0,0) stays pure blue (0xFF00_00FF)
        assert_eq!(mem.read_u32(RSX_VRAM_BASE + fb_off).unwrap(), 0xFF00_00FF);
        // Inside quad (8,8) is ~50% red + ~50% blue => R ~= 128, G == 0, B ~= 127
        let blended = mem
            .read_u32(RSX_VRAM_BASE + fb_off + 8 * 32 * 4 + 8 * 4)
            .unwrap()
            .to_be_bytes();
        assert!((blended[1] as i32 - 128).abs() <= 2, "R={}", blended[1]);
        assert_eq!(blended[2], 0);
        assert!((blended[3] as i32 - 127).abs() <= 2, "B={}", blended[3]);
    }

    #[test]
    fn test_rsx_scissor_clips_triangles() {
        let mem = MemoryBus::new().unwrap();
        let mut rsx = RsxEngine::new();
        rsx.init_vram(&mem).unwrap();
        let fb_off = 0x0010_0000;
        rsx.surface_color_offset = fb_off;
        rsx.surface_color_pitch = 32 * 4;
        rsx.surface_clip_w = 32;
        rsx.surface_clip_h = 32;
        rsx.scissor = raster::RsxScissor {
            enabled: true,
            x: 0,
            y: 0,
            w: 8,
            h: 8,
        };
        let verts = [
            raster::RsxVertex { pos: [0.0, 0.0, 0.0, 1.0], color: [0.0, 1.0, 0.0, 1.0], uv: [0.0, 0.0], ..Default::default() },
            raster::RsxVertex { pos: [20.0, 0.0, 0.0, 1.0], color: [0.0, 1.0, 0.0, 1.0], uv: [0.0, 0.0], ..Default::default() },
            raster::RsxVertex { pos: [0.0, 20.0, 0.0, 1.0], color: [0.0, 1.0, 0.0, 1.0], uv: [0.0, 0.0], ..Default::default() },
        ];
        raster::draw_primitives(&rsx, &mem, raster::CELL_GCM_PRIMITIVE_TRIANGLES, &verts);
        // (2,2) inside scissor -> green
        assert_eq!(
            mem.read_u32(RSX_VRAM_BASE + fb_off + 2 * 32 * 4 + 2 * 4).unwrap(),
            0xFF00_FF00
        );
        // (10,2) inside triangle but outside scissor -> untouched (0)
        assert_eq!(
            mem.read_u32(RSX_VRAM_BASE + fb_off + 2 * 32 * 4 + 10 * 4).unwrap(),
            0
        );
    }
}
