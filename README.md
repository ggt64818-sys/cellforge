# CellForge

An experimental **PlayStation 3** emulator written from scratch in **Rust** and **Vulkan**.

CellForge implements a custom Cell Broadband Engine (PPC64 PPU + 128-bit SPU) with native x86-64 JIT compilers, an RSX (NV40) Vulkan renderer with SPIR-V vertex shader translation and hardware 3D depth buffering, an LV2 microkernel & HLE subsystem, Windows WASAPI 48 kHz audio, and an integrated `egui` launcher and debugger.

![Rayman Legends running in CellForge](docs/screenshots/rayman-legends.jpg)

> **Status: Early Alpha (`v0.1.0-alpha`)** — First playable milestone. **Rayman Legends** runs in-game at 60 FPS with audio and Xbox controller support; **LittleBigPlanet 3** boots, installs GameData, executes Sony `Wws_Job` SPURS 2.x SPU jobs, and reaches loading/warning screens.

---

## Highlights

- **PPU (PowerPC64 + VMX/AltiVec):** Interpreter + native x86-64 JIT with SSE2 VMX lowering, FPU, and 32/64-bit atomic reservations (`lwarx`/`stwcx.`/`ldarx`/`stdcx.`).
- **SPU (128-bit Cell SPU):** Interpreter + native x86-64 SSE2 JIT (~98.8% opcode coverage), full MFC DMA (including DMA list stall-and-notify), event/interrupt controller (`ch0`/`ch1`/`ch2`, `SRR0`, `iret`), SPURS Taskset runner (MultiStream audio), and SPURS 2.x Policy Module execution (`Wws_Job`).
- **RSX (NV40) → Vulkan:** FIFO command processor, NV40 Vertex Program → SPIR-V compiler, hardware `D32_SFLOAT` depth buffer, persistent staging texture uploader, SSBO/pipeline caches, and 60 FPS frame pacing.
- **Audio & Input:** `cellAudio` / `cellAudioOut` HLE with Windows WASAPI 48 kHz mixer, 7.1→stereo downmix, and soft-knee limiter; `cellPad` with keyboard and Xbox XInput controller support.
- **GUI & Tooling:** Built-in `egui` game launcher, live F1 debugger overlay (FPS, PPU/GCM/SPU/GPU frame timings, registers, audio stats, last VFS file), and headless CLI mode for automated testing.
- **Test Suite:** 79/79 workspace unit tests passing, including a live Vulkan NV40-VP→SPIR-V pipeline compilation test.

---

## Compatibility

| Game | Title ID | Status | Notes |
| --- | --- | --- | --- |
| **Rayman Legends** | `BLES01863` | **Playable** | 60 FPS gameplay, 48 kHz MultiStream audio, Xbox gamepad + keyboard, save data. |
| **LittleBigPlanet 3** | EUR | **Intro / Loading** | Boots, installs 631 GameData files to `/dev_hdd0`, runs `Wws_Job` SPU jobs, renders loading/warning screens (3,500+ flips, 23k+ draws). 3D Pod & audio WIP. |

---

## Architecture

The workspace is organized into 9 crates (~32,000 lines of Rust):

| Crate | Responsibility |
| --- | --- |
| `cellforge-memory` | PS3 32-bit virtual address space, Main RAM / RSX VRAM mapping, 128-byte cache-line reservations |
| `cellforge-ppu` | PowerPC64 + VMX/AltiVec interpreter and native x86-64 JIT compiler |
| `cellforge-spu` | 128-bit SPU interpreter, native x86-64 SSE2 JIT, MFC DMA & list stall/notify, interrupt controller |
| `cellforge-loader` | Big-Endian PPC64 ELF/PRX loader, `PT_PROC_PARAM`, NID import stub generation |
| `cellforge-rsx` | NV40 FIFO parser, texture decoder, NV40 Vertex Program → SPIR-V compiler, Vulkan renderer |
| `cellforge-lv2` | LV2 syscalls, preemptive multi-thread scheduler, sync primitives, VFS, HLE (`cellGcm`, `cellSpurs`, `cellFs`, `cellAudio`, `cellPad`, `cellSaveData`, etc.) |
| `cellforge-audio` | Windows WASAPI 48 kHz output stream, ring buffer, soft-knee limiter |
| `cellforge-input` | Keyboard & Windows XInput (Xbox controller) → `cellPad` mapper |
| `cellforge-app` | CLI entry point, headless runner, Vulkan + `egui` launcher & F1 debugger |

---

## Requirements

- **OS:** Windows 10/11 (x86-64)
- **GPU:** Vulkan-capable GPU with up-to-date drivers
- **Build:** Rust toolchain (stable, 2021 edition)
- **Game Data:** Legally owned, **decrypted** PS3 game dump (`PS3_GAME/USRDIR/EBOOT.ELF`). Official PS3 firmware (`/dev_flash`) is optional for games that load system audio/codec modules (such as MultiStream MP3).

---

## Building & Running

```powershell
# Build release binary
cargo build --release

# Run all unit tests (79 tests)
cargo test --workspace

# Launch the Vulkan + egui GUI launcher
.\target\release\cellforge.exe

# Boot an extracted PS3_GAME directory directly
.\target\release\cellforge.exe --game-dir "D:\PS3\Rayman Legends\PS3_GAME"

# Run the built-in 2D Vulkan demo (no game files required)
.\target\release\cellforge.exe --demo-2d

# Run headless for testing / benchmarking
.\target\release\cellforge.exe --headless --game-dir "D:\PS3\Rayman Legends\PS3_GAME" --max-flips 1000 --max-steps 5000000000
```

### Controls

- **Keyboard:** `WASD` / Arrow Keys = D-Pad, `Space` = Cross (✕), `Esc` = Quit
- **Gamepad:** Xbox / XInput controller auto-detected
- **Hotkeys:** `F1` = Toggle Debugger / Frame Profiler, `F5` = Pause / Resume

---

## Current Limitations & Roadmap

- [ ] NV40 Fragment Program → SPIR-V shader compiler for full 3D lighting/materials
- [ ] LittleBigPlanet 3 3D Pod gameplay, B8 font rendering, and FMOD audio
- [ ] SPU JIT integration for SPURS 2.x Policy Modules (`Wws_Job`)
- [ ] Built-in SELF / EDAT / SDAT decryption
- [ ] Broader HLE / LV2 syscall coverage for additional commercial titles
- [ ] Linux / macOS platform backends

---

## Legal & License

CellForge is an independent, clean-room emulator project for educational and preservation purposes. **No copyrighted games, BIOS, encryption keys, or Sony firmware files are included in this repository.** PlayStation 3 is a registered trademark of Sony Interactive Entertainment Inc.

Licensed under the [MIT License](LICENSE).
