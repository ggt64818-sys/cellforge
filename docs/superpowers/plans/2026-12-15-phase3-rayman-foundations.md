# CellForge PS3 Emulator — Phase 3 (Rayman Legends Foundations: `cellAudio`, `cellforge-spu`, PRX/NID Linker & RSX 2D/2.5D Textured Meshes)

**Goal:** Build the four core subsystems required to progress from 2D homebrew toward **Rayman Legends (PS3)** — `cellAudio` (48 kHz f32 mixer + Windows WASAPI via `cpal`), `cellforge-spu` (128-bit SIMD SPU interpreter + 256 KiB Local Store + MFC DMA), PRX/SPRX dynamic relocations & NID import linking in `cellforge-loader`, and RSX 2D/2.5D textured/alpha-blended triangle/quad rendering in `cellforge-rsx` — wired into `cellforge-lv2` and verified end-to-end in `cellforge-app`.

**Architecture:** Extends the 7-crate workspace to 9 crates (`cellforge-audio` and `cellforge-spu`), matching the full 9-crate layout from the approved design spec. All new subsystems are 100% headless-testable via `cargo test --workspace` without requiring audio hardware, a GPU window, or retail PS3 firmware.

**Spec:** `docs/superpowers/specs/2026-12-14-ps3-emulator-design.md`

## Tasks
1. **`cellforge-audio`**: 8-port 48 kHz f32 BE ring-buffer mixer + optional Windows WASAPI output (`cpal`).
2. **`cellforge-spu`**: `#[repr(C, align(16))] SpuThreadState` (128×128-bit GPRs + 256 KiB Local Store), MFC DMA (`get`/`put`/`getllar`/`putllc`), mailboxes/channels, and core SPU SIMD interpreter.
3. **`cellforge-loader` PRX/NID**: PS3 PRX/SPRX import stub table parser, PPC64 relocations (`ADDR32`/`ADDR64`/`ADDR16_LO`/`ADDR16_HI`/`ADDR16_HA`/`REL24`), and automatic NID → HLE stub linker.
4. **`cellforge-rsx` 2D/2.5D Pipeline**: NV40 texture units, vertex arrays, immediate `BEGIN_END` triangles/quads, alpha blending, viewport/scissor clipping, and textured mesh rasterizer.
5. **`cellforge-lv2` & `cellforge-app`**: Wire `cellAudio`, `cellSysutil`, and `sys_spu` syscalls/HLE NIDs + end-to-end SPU DMA offload, textured alpha-blended RSX FIFO, and audio mixer tests.
