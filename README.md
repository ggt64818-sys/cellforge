# CellForge

An experimental **PlayStation 3 Static Recompiler (`cellforge-recomp`) & Rust/Vulkan Runtime** built from scratch.

CellForge translates decrypted PS3 PowerPC64 (`EBOOT.elf`) executables ahead-of-time into **native x86-64 C / DLLs** and runs them on a lightweight **Rust + Vulkan** runtime implementing the Cell SPU (128-bit SSE2 JIT), RSX (NV40 → Vulkan + SPIR-V), LV2 microkernel & HLE subsystems, Windows WASAPI 48 kHz audio, and XInput/keyboard input.

![Rayman Legends running in CellForge](docs/screenshots/rayman-legends.jpg)

> **Status: Early Alpha (`v0.2.0-alpha`)** — **Rayman Legends** runs natively via static recompilation at a locked **60 FPS** with clean 48 kHz WASAPI audio (0 underruns, 0 clicks) and keyboard/Xbox controls. **LittleBigPlanet 3** statically recompiles all **40,071 functions** (93.5% native x86-64), plays full-color 720p Bink intro video with FMOD SPU audio, and reaches the deferred renderer / Pod transition.

---

## Highlights

- **Static PPC64 → x86-64 Recompiler (`cellforge-recomp`):** Ahead-of-time static translator that lifts PS3 PowerPC64 ELF binaries into C translation units compiled to native x86-64 DLLs (tested on *Rayman Legends* and *LittleBigPlanet 3* — 40,071 functions).
- **SPU (128-bit Cell SPU):** Interpreter + native x86-64 SSE2 JIT (**99.9%** opcode coverage on Bink SPU), full MFC DMA (including DMA list stall-and-notify), event/interrupt controller (`ch0`/`ch1`/`ch2`, `SRR0`, `iret`), SPURS Taskset runner (MultiStream & FMOD audio), and SPURS 2.x Policy Module execution (`Wws_Job`).
- **RSX (NV40) → Vulkan:** FIFO command processor, NV40 Vertex Program → SPIR-V compiler, hardware `D32_SFLOAT` depth buffer, 3-plane YUV420 (BT.601) Bink video decoding, fast parallel DXT1/3/5 & Main RAM texture decoding, offscreen headless Vulkan verification, and 60 FPS frame pacing.
- **Audio & Input:** `cellAudio` / `cellAudioOut` HLE with exact 48 kHz Windows WASAPI pacing, pre-buffering (0 underruns), 7.1→stereo downmix, and soft-knee limiter; `cellPad` with full keyboard and Xbox XInput controller support.
- **GUI & Tooling:** Built-in `egui` launcher, live F1 debugger overlay (FPS, PPU/GCM/SPU/GPU timings, registers, audio diagnostics), and headless CLI mode for automated visual/audio regression testing.
- **Test Suite:** 81/81 workspace unit tests passing, including live Vulkan NV40-VP→SPIR-V pipeline compilation tests.

---

## Compatibility

| Game | Title ID | Status | Notes |
| --- | --- | --- | --- |
| **Rayman Legends** | `BLES01863` | **Playable (60 FPS)** | Native x86-64 recompiled DLL, locked 60 FPS (`avg 8.16 ms`), clean 48 kHz MultiStream audio (0 underruns), Xbox gamepad + keyboard, save data. |
| **LittleBigPlanet 3** | `BCES01663` | **Intro / Pod WIP** | 40,071 functions statically recompiled, full-color 720p Bink intro + FMOD SPU audio, 99.9% SPU JIT on Bink, boots past intro to deferred renderer / Pod transition. 3D Pod meshes & 60 FPS WIP. |

---

## Architecture

The workspace is organized into 10 crates:

| Crate | Responsibility |
| --- | --- |
| `cellforge-recomp` | Ahead-of-time PPC64 ELF → C → native x86-64 DLL static recompiler & packager |
| `cellforge-memory` | PS3 32-bit virtual address space, Main RAM / RSX VRAM mapping, 128-byte cache-line reservations |
| `cellforge-ppu` | PowerPC64 + VMX/AltiVec fallback interpreter and x86-64 JIT |
| `cellforge-spu` | 128-bit SPU interpreter, native x86-64 SSE2 JIT, MFC DMA & list stall/notify, interrupt controller |
| `cellforge-loader` | Big-Endian PPC64 ELF/PRX loader, `PT_PROC_PARAM`, NID import stub generation |
| `cellforge-rsx` | NV40 FIFO parser, parallel texture & YUV420 Bink decoder, NV40 VP → SPIR-V compiler, Vulkan + offscreen renderer |
| `cellforge-lv2` | LV2 syscalls, preemptive multi-thread scheduler, sync primitives, VFS, HLE (`cellGcm`, `cellSpurs`, `cellFs`, `cellAudio`, `cellPad`, `cellSaveData`, `sys_net`, etc.) |
| `cellforge-audio` | Windows WASAPI 48 kHz output stream, pre-buffered ring buffer, soft-knee limiter |
| `cellforge-input` | Keyboard & Windows XInput (Xbox controller) → `cellPad` mapper |
| `cellforge-app` | Runtime host, CLI / headless runner, Vulkan + `egui` UI & F1 debugger |

---

## Requirements

- **OS:** Windows 10/11 (x86-64)
- **GPU:** Vulkan-capable GPU with up-to-date drivers
- **Build:** Rust toolchain (stable, 2021 edition) + MSVC / Clang (for compiling statically recompiled game DLLs)
- **Game Data:** Legally owned, **decrypted** PS3 game dump (`PS3_GAME/USRDIR/EBOOT.ELF`). Official PS3 firmware (`/dev_flash`) is optional for games that load system audio/codec modules (such as MultiStream MP3).

---

## Building & Running

```powershell
# Build runtime and static recompiler
cargo build --release

# Run all unit tests (81 tests)
cargo test --workspace

# Statically recompile a PS3 EBOOT.elf to a native x86-64 DLL
.\target\release\cellforge-recomp.exe "D:\PS3\Rayman Legends\PS3_GAME\USRDIR\EBOOT.elf" --out recomp_out

# Run a game using its statically recompiled DLL
.\target\release\cellforge.exe --game-dir "D:\PS3\Rayman Legends\PS3_GAME" --recomp recomp_out\game_recomp.dll

# Run headless for automated testing / benchmarking
.\target\release\cellforge.exe --headless --game-dir "D:\PS3\Rayman Legends\PS3_GAME" --recomp recomp_out\game_recomp.dll --max-flips 1000 --max-steps 5000000000
```

### Controls

- **Keyboard:** `WASD` / Arrow Keys = D-Pad, `Space` = Cross (✕), `X`/`E` = Square, `C`/`Q` = Circle, `Enter` = Start, `Esc` = Quit
- **Gamepad:** Xbox / XInput controller auto-detected
- **Hotkeys:** `F1` = Toggle Debugger / Frame Profiler, `F5` = Pause / Resume

---

## Current Limitations & Roadmap

- [ ] Native SIMD lowering for VMX/AltiVec instructions in `cellforge-recomp`
- [ ] LittleBigPlanet 3 full 3D Pod & 60 FPS gameplay
- [ ] NV40 Fragment Program → SPIR-V shader compiler for full 3D deferred lighting/materials
- [ ] Ahead-of-time SPU static recompilation alongside SPU SSE2 JIT
- [ ] Broader HLE / LV2 syscall coverage for additional commercial PS3 titles
- [ ] Linux / macOS platform backends

---

## Legal & License

CellForge is an independent, clean-room static recompiler and runtime project for educational and preservation purposes. **No copyrighted games, BIOS, encryption keys, or Sony firmware files are included in this repository.** PlayStation 3 is a registered trademark of Sony Interactive Entertainment Inc.

Licensed under the [MIT License](LICENSE).
