# CellForge PS3 Emulator — Phase 2 (RSX → Vulkan, `cellGcmSys`, `cellPad` & `egui` Debugger) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Bring up live PS3 2D graphics, input, and visual debugging — adding `cellforge-input` (`cellPad`), `cellforge-rsx` (NV40 FIFO parser, pure-Rust SPIR-V emitter, RSX framebuffer/2D rasterizer, and Vulkan `ash` presenter for GTX 1080 Ti), `cellGcmSys`/`cellPad` HLE NIDs in `cellforge-lv2`, and a `winit` + Vulkan + `egui` desktop window in `cellforge-app` running an interactive 2D PowerPC64 PS3 demo controlled from the keyboard.

**Architecture:** Extends the 5-crate workspace with `cellforge-input` and `cellforge-rsx`. `cellforge-rsx` cleanly separates headless RSX state/FIFO/rasterization (100% unit-testable without a GPU window) from `VulkanRenderer` (`ash` + `ash-window`, presenting RGBA8 frames and an `egui` debugger overlay). `cellforge-lv2` exposes real PS3 `cellGcmSys` and `cellPad` HLE NID stubs wired to `RsxEngine` and `InputManager`. `cellforge-app` adds `--demo-2d` and windowed execution alongside the existing headless CLI.

**Tech Stack:** Rust (Edition 2021), `ash` (raw Vulkan 1.3 bindings), `ash-window`, `raw-window-handle`, `winit`, `egui`, existing workspace crates (`cellforge-memory`, `cellforge-ppu`, `cellforge-loader`, `cellforge-lv2`). Zero external C++ shader compilers (`shaderc`/`glslc`) required — SPIR-V is emitted directly in pure Rust.

**Spec:** `docs/superpowers/specs/2026-12-14-ps3-emulator-design.md`

## Global Constraints

- Target host: Windows 11 Pro x86-64, AMD Ryzen 5 5600X, NVIDIA GeForce GTX 1080 Ti (`vulkan-1.dll` verified present).
- Phase 2 MUST remain 100% firmware-free and all unit/integration tests MUST pass headlessly via `cargo test --workspace`.
- All 39 Phase 0–1 tests MUST remain green.
- RSX VRAM lives at `RSX_VRAM_BASE = 0xC000_0000` inside `MemoryBus` (Big-Endian).

## Review Focus

1. **RSX FIFO malformed/infinite command stream:** A buggy or hostile FIFO with a self-jump or out-of-bounds `PUT`/`GET` must terminate cleanly after a bounded command limit without panicking or looping forever. (Pinned by `test_rsx_fifo_handles_out_of_bounds_and_loop_guard` in Task 2.)
2. **Display buffer bounds & pitch validation:** Setting a display buffer whose `offset + pitch * height` exceeds mapped VRAM must not panic or read unmapped memory during flip/present. (Pinned by `test_rsx_flip_rejects_out_of_bounds_display_buffer` in Task 2.)
3. **Pure-Rust SPIR-V binary validity:** Emitted SPIR-V modules must start with the exact SPIR-V magic (`0x07230203`), valid version/bound header, and pass structural word-count validation before being handed to Vulkan `vkCreateShaderModule`. (Pinned by `test_spirv_modules_have_valid_headers_and_structure` in Task 2.)
4. **Input serialization Big-Endian layout (`CellPadData`):** `cellPadGetData` must serialize `len` and `button[0..=7]` in PS3 Big-Endian order and return `CELL_EFAULT` on unmapped output pointers. (Pinned by `test_cell_pad_data_big_endian_layout_and_efault` in Task 1.)
5. **Headless 2D interactive ELF verification:** `--demo-2d` must boot, initialize `cellGcmSys` + `cellPad`, render non-zero pixels, move the 2D sprite in response to `DPAD_RIGHT`, and flip frames cleanly in automated tests. (Pinned by `test_demo_2d_elf_renders_frame_and_responds_to_pad` in Task 5.)

---

### File Structure

```text
crates/
├── cellforge-input/
│   ├── Cargo.toml
│   └── src/lib.rs           # PadState, PadButtons, InputManager, write_cell_pad_data
├── cellforge-rsx/
│   ├── Cargo.toml
│   └── src/
│       ├── lib.rs           # RsxEngine, DisplayBuffer, PresentedFrame, RSX_VRAM_BASE
│       ├── fifo.rs          # NV40 FIFO command decoder (clear, surface, begin/end, quads/tris, flip)
│       ├── spirv.rs         # Pure-Rust SPIR-V 1.0 binary assembler (textured quad + egui UI shaders)
│       └── vulkan.rs        # ash + ash-window Vulkan presenter + egui overlay renderer
├── cellforge-lv2/src/
│   ├── hle.rs               # Modify: add cellGcmSys & cellPad NIDs
│   ├── lib.rs               # Modify: attach RsxEngine + InputManager to Lv2Kernel
│   └── syscalls.rs          # Modify: dispatch cellGcmSys & cellPad HLE functions
├── cellforge-loader/src/
│   └── test_elf.rs          # Modify: add build_demo_2d_elf() interactive 2D PS3 PPU program
└── cellforge-app/
    ├── Cargo.toml           # Modify: add cellforge-input, cellforge-rsx, winit, egui
    └── src/
        ├── lib.rs           # Modify: headless step-to-flip helper + Phase 2 integration tests
        ├── gui.rs           # Create: winit + Vulkan + egui interactive debugger window
        └── main.rs          # Modify: add --demo-2d and --headless flags
```

---

### Task 1: `cellforge-input` (`cellPad` HLE & Thread-Safe Pad State)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-input` to workspace)
- Create: `crates/cellforge-input/Cargo.toml`
- Create: `crates/cellforge-input/src/lib.rs`

**Interfaces:**
- Consumes: `cellforge_memory::MemoryBus`.
- Produces:
  - `pub mod buttons` (PS3 `CELL_PAD_CTRL_LEFT`, `RIGHT`, `UP`, `DOWN`, `START`, `SELECT`, `CROSS`, `CIRCLE`, `SQUARE`, `TRIANGLE`, `L1`, `R1`, `L2`, `R2`).
  - `pub struct PadState { pub connected: bool, pub digital1: u16, pub digital2: u16, pub rx: u16, pub ry: u16, pub lx: u16, pub ly: u16 }`
  - `pub struct InputManager` (`Clone`, backed by `Arc<Mutex<[PadState; 4]>>`): `set_button(port, is_d2, mask, pressed)`, `get_state(port) -> PadState`, `write_cell_pad_data(port, mem, out_ptr) -> Result<(), u64>`.

- [ ] **Step 1: Add crate & write failing test `test_cell_pad_data_big_endian_layout_and_efault`**
- [ ] **Step 2: Run `cargo test -p cellforge-input` (RED)**
- [ ] **Step 3: Implement `PadState`, `InputManager`, and `write_cell_pad_data`**
- [ ] **Step 4: Run `cargo test -p cellforge-input` (GREEN)**
- [ ] **Step 5: Commit**

---

### Task 2: `cellforge-rsx` Core (RSX State, NV40 FIFO Parser, 2D Rasterizer & Pure-Rust SPIR-V Emitter)

**Files:**
- Modify: `Cargo.toml` (add `crates/cellforge-rsx` + `ash`, `ash-window`, `raw-window-handle`, `winit`, `egui` workspace deps)
- Create: `crates/cellforge-rsx/Cargo.toml`
- Create: `crates/cellforge-rsx/src/lib.rs`
- Create: `crates/cellforge-rsx/src/fifo.rs`
- Create: `crates/cellforge-rsx/src/spirv.rs`

**Interfaces:**
- Consumes: `cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE}`.
- Produces:
  - `pub const RSX_VRAM_BASE: u32 = 0xC000_0000;`
  - `pub const RSX_VRAM_INITIAL_SIZE: u32 = 16 * 1024 * 1024;` (16 MiB committed initially for 2D/early 3D)
  - `pub struct DisplayBuffer { pub offset: u32, pub pitch: u32, pub width: u32, pub height: u32 }`
  - `pub struct PresentedFrame { pub width: u32, pub height: u32, pub rgba: Vec<u8>, pub flip_count: u64 }`
  - `pub struct RsxEngine`: `init_vram(&mut self, mem)`, `set_display_buffer(id, buf)`, `process_fifo(&mut self, mem, get, put, max_cmds)`, `flip(&mut self, mem, buffer_id) -> Result<(), RsxError>`, `take_latest_frame() -> Option<PresentedFrame>`, `stats() -> RsxStats`.
  - `spirv::build_blit_vert_spv() -> Vec<u32>`, `spirv::build_blit_frag_spv() -> Vec<u32>`, `spirv::build_egui_vert_spv() -> Vec<u32>`, `spirv::build_egui_frag_spv() -> Vec<u32>`.

- [ ] **Step 1: Write failing tests `test_rsx_fifo_clear_and_quad_render`, `test_rsx_fifo_handles_out_of_bounds_and_loop_guard`, `test_rsx_flip_rejects_out_of_bounds_display_buffer`, `test_spirv_modules_have_valid_headers_and_structure`**
- [ ] **Step 2: Run `cargo test -p cellforge-rsx` (RED)**
- [ ] **Step 3: Implement `RsxEngine`, `fifo.rs`, and `spirv.rs`**
- [ ] **Step 4: Run `cargo test -p cellforge-rsx` (GREEN)**
- [ ] **Step 5: Commit**

---

### Task 3: `cellforge-rsx` Vulkan Presenter & `egui` Overlay Renderer (`ash`)

**Files:**
- Create: `crates/cellforge-rsx/src/vulkan.rs`
- Modify: `crates/cellforge-rsx/src/lib.rs`

**Interfaces:**
- Consumes: `ash`, `ash_window`, `raw_window_handle::{HasDisplayHandle, HasWindowHandle}`, `egui`, `spirv::*`, `PresentedFrame`.
- Produces:
  - `pub struct VulkanRenderer`:
    - `pub fn new<W: HasDisplayHandle + HasWindowHandle>(window: &W, width: u32, height: u32) -> Result<Self, VulkanError>`
    - `pub fn device_name(&self) -> &str`
    - `pub fn resize(&mut self, width: u32, height: u32) -> Result<(), VulkanError>`
    - `pub fn render_frame(&mut self, frame: Option<&PresentedFrame>, egui_primitives: &[egui::ClippedPrimitive], egui_textures_delta: &egui::TexturesDelta, screen_size: [f32; 2]) -> Result<(), VulkanError>`

- [ ] **Step 1: Write `vulkan.rs` with Vulkan instance/physical-device (preferring discrete GPU), swapchain, framebuffer blit pipeline, and `egui` 2D overlay pipeline + unit test `test_vulkan_entry_loads_and_enumerates_gpu`**
- [ ] **Step 2: Run `cargo test -p cellforge-rsx` (verify GTX 1080 Ti is detected via `ash::Entry::load()`!)**
- [ ] **Step 3: Commit**

---

### Task 4: `cellGcmSys` & `cellPad` HLE Integration (`cellforge-lv2` + `cellforge-loader`)

**Files:**
- Modify: `crates/cellforge-lv2/Cargo.toml` (add `cellforge-input`, `cellforge-rsx`)
- Modify: `crates/cellforge-lv2/src/hle.rs`
- Modify: `crates/cellforge-lv2/src/lib.rs`
- Modify: `crates/cellforge-lv2/src/syscalls.rs`
- Modify: `crates/cellforge-loader/src/test_elf.rs` (add `build_demo_2d_elf()`)

**Interfaces:**
- Produces:
  - New `HleFunction` variants & NIDs in `HleRegistry`:
    - `cellGcmSys`: `cellGcmInit` (`0xB2E7_61D4`), `cellGcmGetConfiguration` (`0xE315_A0B2`), `cellGcmSetDisplayBuffer` (`0xA53D_12AE`), `cellGcmSetFlip` (`0xDC09_357E`), `cellGcmGetFlipStatus` (`0x72A5_77CE`), `cellGcmResetFlipStatus` (`0x983F_B9AA`), `cellGcmSetWaitFlip` (`0xA41E_F7E8`).
    - `cellPad`: `cellPadInit` (`0x1CF9_8800`), `cellPadEnd` (`0x4D9B_75D5`), `cellPadGetData` (`0x8B72_CDA1`), `cellPadGetInfo2` (`0xA703_A51D`).
  - `Lv2Kernel` exposes `pub rsx: RsxEngine` and `pub input: InputManager`.
  - `test_elf::build_demo_2d_elf() -> Vec<u8>` — interactive 2D PS3 PowerPC64 ELF that initializes `cellGcmSys` + `cellPad`, clears a 640×360 ARGB8 framebuffer in RSX VRAM, draws a movable 2D sprite box driven by D-Pad, and calls `cellGcmSetFlip` every frame.

- [ ] **Step 1: Write failing test `test_gcm_and_pad_hle_stubs_work` in `cellforge-lv2`**
- [ ] **Step 2: Run `cargo test -p cellforge-lv2` (RED)**
- [ ] **Step 3: Implement `cellGcmSys` & `cellPad` HLE dispatch in `cellforge-lv2` and `build_demo_2d_elf()` in `cellforge-loader`**
- [ ] **Step 4: Run `cargo test -p cellforge-lv2 -p cellforge-loader` (GREEN)**
- [ ] **Step 5: Commit**

---

### Task 5: Interactive Vulkan Window, `egui` Debugger & Phase 2 Integration Tests (`cellforge-app`)

**Files:**
- Modify: `crates/cellforge-app/Cargo.toml`
- Modify: `crates/cellforge-app/src/lib.rs`
- Create: `crates/cellforge-app/src/gui.rs`
- Modify: `crates/cellforge-app/src/main.rs`

**Interfaces:**
- Produces:
  - `pub struct EmulatorSession` in `cellforge-app/src/lib.rs`: step-by-step / per-frame execution (`step_one`, `step_until_flip_or_budget`) shared between headless tests and the live `winit` + Vulkan GUI!
  - `gui::run_windowed(elf_bytes, cfg)`: opens 1280×720 `winit` window titled `"CellForge PS3 — <GPU Name>"`, runs `EmulatorSession`, maps Arrow/WASD/Z/X/Enter to `cellPad`, renders RSX frames via `VulkanRenderer`, and draws an `egui` debugger overlay (`F1` toggle: FPS, Pause/Step, PPU registers, RSX flip count, active buttons).
  - CLI flags: `--demo-2d`, `--headless`, `--max-flips <N>`.

- [ ] **Step 1: Write failing integration test `test_demo_2d_elf_renders_frame_and_responds_to_pad` in `cellforge-app/src/lib.rs`**
- [ ] **Step 2: Run `cargo test -p cellforge-app` (RED)**
- [ ] **Step 3: Implement `EmulatorSession`, `gui.rs`, and update `main.rs`**
- [ ] **Step 4: Run `cargo test --workspace` and verify all tests pass + `cargo build -p cellforge-app` succeeds cleanly**
- [ ] **Step 5: Commit**
