//! Interactive `winit` + Vulkan (`ash`) + `egui` launcher & debugger window for CellForge PS3.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use cellforge_input::{buttons, XInputPoller};
use cellforge_loader::test_elf;
use cellforge_rsx::vulkan::VulkanRenderer;
use cellforge_rsx::PresentedFrame;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::{EmulatorSession, RunConfig};

/// Loads a PS3_GAME directory (or standalone ELF file) into `(elf_bytes, RunConfig)`.
pub fn load_game_or_elf(path: &Path) -> Result<(Vec<u8>, RunConfig), String> {
    let mut mounts: Vec<(String, PathBuf)> = Vec::new();
    let local_hdd0 = PathBuf::from("dev_hdd0");
    let _ = fs::create_dir_all(&local_hdd0);
    mounts.push(("/dev_hdd0".to_owned(), local_hdd0));
    if let Some(dev_flash) = crate::discover_dev_flash() {
        eprintln!("[CELLFORGE] Mounted /dev_flash -> {}", dev_flash.display());
        mounts.push(("/dev_flash".to_owned(), dev_flash));
    }

    let elf_path = if path.is_dir() {
        let ps3_game = if path.join("USRDIR").exists() {
            path.to_path_buf()
        } else if path.join("PS3_GAME").join("USRDIR").exists() {
            path.join("PS3_GAME")
        } else {
            path.to_path_buf()
        };
        let bdvd_root = ps3_game.parent().unwrap_or(&ps3_game).to_path_buf();
        mounts.push(("/dev_bdvd".to_owned(), bdvd_root));
        mounts.push(("/app_home".to_owned(), ps3_game.clone()));

        let candidate_elf = ps3_game.join("USRDIR").join("EBOOT.ELF");
        let candidate_bin = ps3_game.join("USRDIR").join("EBOOT.BIN");
        if candidate_elf.exists() {
            candidate_elf
        } else {
            candidate_bin
        }
    } else {
        path.to_path_buf()
    };

    let bytes = fs::read(&elf_path)
        .map_err(|e| format!("Failed to read '{}': {e}", elf_path.display()))?;
    let cfg = RunConfig {
        mounts,
        ..Default::default()
    };
    Ok((bytes, cfg))
}

struct DetectedGame {
    title: String,
    path: PathBuf,
}

fn scan_default_games() -> Vec<DetectedGame> {
    let mut found = Vec::new();
    let candidates = [
        (
            "LittleBigPlanet 3 (BCES01663)",
            PathBuf::from(r"E:\MARAT\GAMES\[L] Little Big Planet 3 [EUR]\PS3_GAME"),
        ),
        (
            "Rayman Legends (BLES01863)",
            PathBuf::from(r"E:\MARAT\GAMES\Rayman Legends Rus\BLES01863\PS3_GAME"),
        ),
        ("Local PS3_GAME", PathBuf::from("PS3_GAME")),
    ];
    for (title, path) in candidates {
        if path.join("USRDIR").join("EBOOT.ELF").exists()
            || path.join("USRDIR").join("EBOOT.BIN").exists()
        {
            found.push(DetectedGame {
                title: title.to_owned(),
                path,
            });
        }
    }
    found
}

struct AppWindow {
    session: Option<EmulatorSession>,
    active_title: String,
    window: Option<Arc<Window>>,
    renderer: Option<VulkanRenderer>,
    egui_ctx: egui::Context,
    egui_events: Vec<egui::Event>,
    pointer_pos: egui::Pos2,
    latest_frame: Option<PresentedFrame>,
    show_debugger: bool,
    paused: bool,
    step_once: bool,
    start_time: Instant,
    last_frame_time: Instant,
    fps_smooth: f32,
    game_fps: f32,
    last_flip_sample_time: Instant,
    last_flip_sample_count: u64,
    detected_games: Vec<DetectedGame>,
    path_input: String,
    launcher_error: Option<String>,
    xinput: XInputPoller,
    xbox_connected: u32,
    fps_limit_60: bool,
    next_frame_deadline: Instant,
    prof_line: String,
    last_gpu_ms: f32,
}

impl AppWindow {
    fn new(mut session: Option<EmulatorSession>, active_title: String) -> Self {
        if let Some(sess) = session.as_mut() {
            sess.start_host_audio();
        }
        let detected_games = scan_default_games();
        let default_path = detected_games
            .first()
            .map(|g| g.path.display().to_string())
            .unwrap_or_else(|| r"E:\MARAT\GAMES\Rayman Legends Rus\BLES01863\PS3_GAME".to_owned());
        Self {
            session,
            active_title,
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            egui_events: Vec::new(),
            pointer_pos: egui::Pos2::ZERO,
            latest_frame: None,
            show_debugger: true,
            paused: false,
            step_once: false,
            start_time: Instant::now(),
            last_frame_time: Instant::now(),
            fps_smooth: 60.0,
            game_fps: 0.0,
            last_flip_sample_time: Instant::now(),
            last_flip_sample_count: 0,
            detected_games,
            path_input: default_path,
            launcher_error: None,
            xinput: XInputPoller::new(),
            xbox_connected: 0,
            fps_limit_60: true,
            next_frame_deadline: Instant::now(),
            prof_line: String::new(),
            last_gpu_ms: 0.0,
        }
    }

    fn boot_path(&mut self, path: &Path, title: &str) {
        match load_game_or_elf(path).and_then(|(bytes, cfg)| {
            EmulatorSession::new(&bytes, &cfg).map_err(|e| e.to_string())
        }) {
            Ok(mut sess) => {
                sess.enable_hw_vulkan(true);
                sess.start_host_audio();
                self.session = Some(sess);
                self.active_title = title.to_owned();
                self.latest_frame = None;
                self.paused = false;
                self.next_frame_deadline = Instant::now();
                self.launcher_error = None;
            }
            Err(err) => {
                self.launcher_error = Some(err);
            }
        }
    }

    fn boot_demo_2d(&mut self) {
        let bytes = test_elf::build_demo_2d_elf();
        let cfg = RunConfig::default();
        match EmulatorSession::new(&bytes, &cfg) {
            Ok(mut sess) => {
                sess.enable_hw_vulkan(true);
                sess.start_host_audio();
                self.session = Some(sess);
                self.active_title = "Built-in 2D PS3 Demo".to_owned();
                self.latest_frame = None;
                self.paused = false;
                self.next_frame_deadline = Instant::now();
                self.launcher_error = None;
            }
            Err(err) => {
                self.launcher_error = Some(err.to_string());
            }
        }
    }

    fn handle_key(&mut self, code: KeyCode, pressed: bool) {
        if self.session.is_none() {
            return;
        }
        if pressed {
            match code {
                KeyCode::F1 => {
                    self.show_debugger = !self.show_debugger;
                    return;
                }
                KeyCode::F5 => {
                    self.paused = !self.paused;
                    return;
                }
                KeyCode::F10 => {
                    self.paused = true;
                    self.step_once = true;
                    return;
                }
                _ => {}
            }
        }
        if let Some(sess) = &self.session {
            let input = sess.input();
            match code {
                KeyCode::ArrowUp | KeyCode::KeyW => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_UP, pressed)
                }
                KeyCode::ArrowDown | KeyCode::KeyS => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_DOWN, pressed)
                }
                KeyCode::ArrowLeft | KeyCode::KeyA => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_LEFT, pressed)
                }
                KeyCode::ArrowRight | KeyCode::KeyD => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_RIGHT, pressed)
                }
                // Cross (Jump / Confirm)
                KeyCode::Space | KeyCode::KeyZ | KeyCode::KeyK => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_CROSS, pressed)
                }
                // Square (Attack / Slap)
                KeyCode::KeyF | KeyCode::KeyJ | KeyCode::KeyX => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_SQUARE, pressed)
                }
                // Circle (Murphy / Action / Back)
                KeyCode::KeyE | KeyCode::KeyL | KeyCode::KeyC => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_CIRCLE, pressed)
                }
                // Triangle
                KeyCode::KeyQ | KeyCode::KeyI | KeyCode::KeyV => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_TRIANGLE, pressed)
                }
                // Sprint / Run (R2 + R1)
                KeyCode::ShiftLeft | KeyCode::ShiftRight => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_R2, pressed);
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_R1, pressed);
                }
                // L1 / L2
                KeyCode::Tab => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_L1, pressed)
                }
                KeyCode::ControlLeft | KeyCode::ControlRight => {
                    input.set_button(0, true, buttons::CELL_PAD_CTRL_L2, pressed)
                }
                KeyCode::Enter => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_START, pressed)
                }
                KeyCode::Backspace => {
                    input.set_button(0, false, buttons::CELL_PAD_CTRL_SELECT, pressed)
                }
                _ => {}
            }
        }
    }
}

impl ApplicationHandler for AppWindow {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("CellForge PS3 Emulator")
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create window"),
        );
        let size = window.inner_size();
        let renderer = VulkanRenderer::new(window.as_ref(), size.width, size.height)
            .expect("failed to initialize Vulkan renderer");
        window.set_title(&format!(
            "CellForge PS3 — Vulkan ({}) [F1: Debugger | F5: Pause | WASD/Arrows + Space]",
            renderer.device_name()
        ));
        self.window = Some(window);
        self.renderer = Some(renderer);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Focused(false) => {
                if let Some(sess) = &self.session {
                    sess.input().clear_all_buttons(0);
                }
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width == 0 || new_size.height == 0 {
                    event_loop.set_control_flow(ControlFlow::Wait);
                } else {
                    event_loop.set_control_flow(ControlFlow::Poll);
                    if let Some(r) = &mut self.renderer {
                        let _ = r.resize(new_size.width, new_size.height);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = egui::pos2(position.x as f32, position.y as f32);
                self.pointer_pos = pos;
                self.egui_events.push(egui::Event::PointerMoved(pos));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let btn = match button {
                    MouseButton::Left => Some(egui::PointerButton::Primary),
                    MouseButton::Right => Some(egui::PointerButton::Secondary),
                    MouseButton::Middle => Some(egui::PointerButton::Middle),
                    _ => None,
                };
                if let Some(button) = btn {
                    self.egui_events.push(egui::Event::PointerButton {
                        pos: self.pointer_pos,
                        button,
                        pressed: state == ElementState::Pressed,
                        modifiers: egui::Modifiers::NONE,
                    });
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        logical_key,
                        text,
                        state,
                        ..
                    },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                if pressed && code == KeyCode::Escape && self.session.is_none() {
                    event_loop.exit();
                    return;
                }
                if self.session.is_none() {
                    if pressed {
                        if let Some(t) = text {
                            let s: String = t.chars().filter(|c| !c.is_control()).collect();
                            if !s.is_empty() {
                                self.egui_events.push(egui::Event::Text(s));
                            }
                        }
                    }
                    let egui_key = match logical_key {
                        Key::Named(NamedKey::Backspace) => Some(egui::Key::Backspace),
                        Key::Named(NamedKey::Delete) => Some(egui::Key::Delete),
                        Key::Named(NamedKey::Enter) => Some(egui::Key::Enter),
                        Key::Named(NamedKey::ArrowLeft) => Some(egui::Key::ArrowLeft),
                        Key::Named(NamedKey::ArrowRight) => Some(egui::Key::ArrowRight),
                        Key::Named(NamedKey::Home) => Some(egui::Key::Home),
                        Key::Named(NamedKey::End) => Some(egui::Key::End),
                        _ => None,
                    };
                    if let Some(key) = egui_key {
                        self.egui_events.push(egui::Event::Key {
                            key,
                            physical_key: None,
                            pressed,
                            repeat: false,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                } else {
                    if pressed && code == KeyCode::Escape {
                        event_loop.exit();
                        return;
                    }
                    self.handle_key(code, pressed);
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame_time).as_secs_f32().max(0.0001);
                self.last_frame_time = now;
                self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

                // Advance PS3 emulation when a game is running
                let mut got_flip = false;
                if let Some(sess) = &mut self.session {
                    sess.set_bench_prof(self.show_debugger);
                    let input = sess.input();
                    self.xbox_connected = self.xinput.poll(&input);
                    let steps_before = sess.steps;
                    let t_emu = Instant::now();
                    if !self.paused {
                        if let Some(frame) = sess.step_until_flip_or_budget(45_000_000) {
                            got_flip = true;
                            self.latest_frame = Some(frame);
                        }
                    } else if self.step_once {
                        self.step_once = false;
                        sess.step_one();
                        if let Some(frame) = sess.take_latest_frame() {
                            got_flip = true;
                            self.latest_frame = Some(frame);
                        }
                    }
                    let emu_ms = t_emu.elapsed().as_secs_f64() * 1000.0;
                    if got_flip {
                        static PREV_UR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        static PREV_ZD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let ur = sess.audio_wasapi_underruns();
                        let (_, zd, clk, _) = sess.audio_qa_stats();
                        let p_ur = PREV_UR.swap(ur, std::sync::atomic::Ordering::Relaxed);
                        let p_zd = PREV_ZD.swap(zd, std::sync::atomic::Ordering::Relaxed);
                        if ur > p_ur || zd > p_zd || emu_ms > 22.0 {
                            if let Ok(exe) = std::env::current_exe() {
                                if let Some(dir) = exe.parent() {
                                    use std::io::Write;
                                    if let Ok(mut f) = std::fs::OpenOptions::new()
                                        .create(true)
                                        .append(true)
                                        .open(dir.join("audio_diag.log"))
                                    {
                                        let (nd, nt) = self.latest_frame.as_ref().and_then(|fr| fr.hw_frame.as_ref()).map(|h| (h.draws.len(), h.new_textures.len())).unwrap_or((0, 0));
                                        let _ = writeln!(
                                            f,
                                            "t={:.2}s f={} emu={:.1}ms gpu={:.1}ms draws={} ntex={} ur={} (+{}) zd={} (+{}) clk={}",
                                            self.start_time.elapsed().as_secs_f64(),
                                            sess.rsx_stats().flip_count,
                                            emu_ms,
                                            self.last_gpu_ms,
                                            nd,
                                            nt,
                                            ur,
                                            ur.saturating_sub(p_ur),
                                            zd,
                                            zd.saturating_sub(p_zd),
                                            clk
                                        );
                                    }
                                }
                            }
                        }
                    }
                    let flips_now = sess.rsx_stats().flip_count;
                    let sample_dt = now.duration_since(self.last_flip_sample_time).as_secs_f32();
                    if sample_dt >= 0.5 {
                        let df = flips_now.saturating_sub(self.last_flip_sample_count);
                        self.game_fps = (df as f32) / sample_dt;
                        if self.show_debugger && df > 0 {
                            let (ppu_s, _rsx_s, _sys_s, spu_s, gcm_s, spu_j, _, _, _) =
                                sess.take_bench_prof();
                            let inv = 1000.0 / (df as f64);
                            let (n_draws, n_cpu) = self
                                .latest_frame
                                .as_ref()
                                .and_then(|f| f.hw_frame.as_ref())
                                .map(|hw| {
                                    let cpu = hw
                                        .draws
                                        .iter()
                                        .filter(|d| {
                                            matches!(
                                                d.kind,
                                                cellforge_rsx::HwDrawKind::Cpu { .. }
                                            )
                                        })
                                        .count();
                                    (hw.draws.len(), cpu)
                                })
                                .unwrap_or((0, 0));
                            self.prof_line = format!(
                                "Frame: PPU {:.1}ms | GCM {:.1}ms | SPU {:.1}ms ({}j) | GPU {:.1}ms | Draws {} ({} cpu)",
                                ppu_s * inv,
                                gcm_s * inv,
                                spu_s * inv,
                                spu_j / df,
                                self.last_gpu_ms,
                                n_draws,
                                n_cpu
                            );
                        }
                        self.last_flip_sample_time = now;
                        self.last_flip_sample_count = flips_now;
                    }
                    let _ = steps_before;
                }

                let size = self.window.as_ref().unwrap().inner_size();
                let screen_size = [size.width.max(1) as f32, size.height.max(1) as f32];
                let raw_input = egui::RawInput {
                    time: Some(self.start_time.elapsed().as_secs_f64()),
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(screen_size[0], screen_size[1]),
                    )),
                    events: std::mem::take(&mut self.egui_events),
                    ..Default::default()
                };

                let gpu_name = self
                    .renderer
                    .as_ref()
                    .map(|r| r.device_name().to_owned())
                    .unwrap_or_default();

                let mut action_boot_path: Option<(PathBuf, String)> = None;
                let mut action_boot_demo = false;
                let mut action_stop = false;

                let has_session = self.session.is_some();
                let show_dbg = self.show_debugger;
                let paused = self.paused;
                let mut fps_limit_60 = self.fps_limit_60;
                let fps = self.fps_smooth;
                let game_fps = self.game_fps;
                let xbox_connected = self.xbox_connected;
                let active_title = self.active_title.clone();
                let prof_line = self.prof_line.clone();
                let sess_snap = self.session.as_ref().map(|s| {
                    let last_file = s.last_opened_file().map(|(p, ok)| {
                        let short = p.rsplit('/').next().unwrap_or(p);
                        format!("[{}] {short}", if ok { "OK" } else { "ERR" })
                    });
                    (
                        s.steps,
                        s.rsx_stats(),
                        s.input().get_state(0),
                        s.current_ppu_state().cloned(),
                        s.halted.as_ref().map(|h| format!("HALTED: {h:?}")),
                        s.audio_stats(),
                        s.audio_wasapi_underruns(),
                        last_file,
                    )
                });

                let full_output = self.egui_ctx.run(raw_input, |ctx| {
                    if !has_session {
                        egui::CentralPanel::default().show(ctx, |ui| {
                            ui.vertical_centered(|ui| {
                                ui.add_space(40.0);
                                ui.heading("CellForge PS3 Emulator");
                                ui.label(format!("Vulkan GPU: {gpu_name}"));
                                ui.add_space(20.0);
                            });

                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.set_min_width(680.0);
                                ui.heading("Detected PS3 Games");
                                ui.separator();
                                if self.detected_games.is_empty() {
                                    ui.label("No default PS3_GAME folders found. Enter a path below.");
                                } else {
                                    for g in &self.detected_games {
                                        ui.horizontal(|ui| {
                                            ui.strong(&g.title);
                                            ui.label(format!("({})", g.path.display()));
                                            if ui.button("Play").clicked() {
                                                action_boot_path =
                                                    Some((g.path.clone(), g.title.clone()));
                                            }
                                        });
                                    }
                                }

                                ui.add_space(16.0);
                                ui.heading("Boot PS3_GAME Folder or Decrypted ELF");
                                ui.separator();
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.path_input)
                                            .desired_width(540.0),
                                    );
                                    if ui.button("Boot").clicked() {
                                        let p = PathBuf::from(self.path_input.trim());
                                        action_boot_path = Some((p, "Custom PS3 Game".to_owned()));
                                    }
                                });

                                ui.add_space(16.0);
                                ui.heading("Built-in Graphics Test");
                                ui.separator();
                                if ui.button("Launch Built-in 2D PS3 Demo (RSX + cellPad)").clicked()
                                {
                                    action_boot_demo = true;
                                }

                                if let Some(err) = &self.launcher_error {
                                    ui.add_space(12.0);
                                    ui.colored_label(egui::Color32::LIGHT_RED, err);
                                }
                            });
                        });
                        return;
                    }

                    if !show_dbg {
                        return;
                    }
                    let Some((
                        steps,
                        rsx_stats,
                        pad,
                        ppu_snap,
                        halted_str,
                        (audio_blks, audio_peak, audio_on),
                        audio_underruns,
                        last_file,
                    )) = &sess_snap
                    else {
                        return;
                    };
                    egui::Window::new("CellForge PS3 Debugger (F1)")
                        .default_pos(egui::pos2(12.0, 12.0))
                        .resizable(false)
                        .show(ctx, |ui| {
                            ui.strong(&active_title);
                            ui.label(format!("GPU: {gpu_name}"));
                            ui.label(format!(
                                "Game: {:.1} FPS | UI: {:.1} FPS | {}",
                                game_fps,
                                fps,
                                if paused { "PAUSED (F5/F10)" } else { "RUNNING (F5)" }
                            ));
                            ui.label(format!(
                                "PPU Steps: {steps} | RSX Flips: {}",
                                rsx_stats.flip_count
                            ));
                            ui.label(format!(
                                "RSX FIFO: {} cmds | Draws: {} ({} verts)",
                                rsx_stats.fifo_commands,
                                rsx_stats.draw_calls,
                                rsx_stats.drawn_vertices
                            ));
                            if !prof_line.is_empty() {
                                ui.label(&prof_line);
                            }
                            ui.label(format!(
                                "Pad0: d1=0x{:04X} d2=0x{:04X} L=({:02X},{:02X}) R=({:02X},{:02X}) | Xbox: {}",
                                pad.digital1,
                                pad.digital2,
                                pad.lx,
                                pad.ly,
                                pad.rx,
                                pad.ry,
                                if xbox_connected > 0 {
                                    format!("Connected ({xbox_connected})")
                                } else {
                                    "Not detected".to_owned()
                                }
                            ));
                            ui.label(format!(
                                "Audio: {} | blocks={} | peak={:.2} | underruns={}",
                                if *audio_on { "RUNNING (48 kHz)" } else { "IDLE" },
                                audio_blks,
                                audio_peak,
                                audio_underruns
                            ));
                            if let Some(lf) = last_file {
                                ui.label(format!("Last file: {lf}"));
                            }
                            if let Some(h) = halted_str {
                                ui.colored_label(egui::Color32::LIGHT_RED, h);
                            }
                            ui.separator();
                            if let Some(st) = ppu_snap {
                                ui.monospace(format!(
                                    "PC=0x{:08X} LR=0x{:08X} CR=0x{:08X}",
                                    st.pc, st.lr, st.cr
                                ));
                                for row in 0..4 {
                                    let b = row * 2;
                                    ui.monospace(format!(
                                        "r{b:02}=0x{:08X}  r{:02}=0x{:08X}",
                                        st.gpr[b],
                                        b + 1,
                                        st.gpr[b + 1]
                                    ));
                                }
                            }
                            ui.separator();
                            let mut turbo_mode = !fps_limit_60;
                            ui.checkbox(&mut turbo_mode, "Turbo / Fast-Forward (Uncapped Speed)");
                            fps_limit_60 = !turbo_mode;
                            if ui.button("Stop / Back to Launcher").clicked() {
                                action_stop = true;
                            }
                            ui.small("Controls: Xbox Pad | WASD/Arrows=Move | Space/Z=Jump(X) | F/J/X=Attack(Sq) | E/C=Action(O) | Shift=Sprint | Enter=Start");
                        });
                });

                self.fps_limit_60 = fps_limit_60;
                if let Some((path, title)) = action_boot_path {
                    self.boot_path(&path, &title);
                } else if action_boot_demo {
                    self.boot_demo_2d();
                } else if action_stop {
                    self.session = None;
                    self.latest_frame = None;
                    self.paused = false;
                }

                let primitives = self
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                if let Some(sess) = &mut self.session {
                    if !self.paused {
                        sess.service_audio_during_wait();
                    }
                }
                if let Some(renderer) = &mut self.renderer {
                    let t_gpu = Instant::now();
                    let _ = renderer.render_frame(
                        self.latest_frame.as_ref(),
                        &primitives,
                        &full_output.textures_delta,
                        screen_size,
                    );
                    self.last_gpu_ms =
                        self.last_gpu_ms * 0.8 + (t_gpu.elapsed().as_secs_f32() * 1000.0) * 0.2;
                }
                if let Some(sess) = &mut self.session {
                    if !self.paused {
                        sess.service_audio_during_wait();
                    }
                }

                // Accurate 60.0 Hz (1.0x speed) frame pacer after each flip:
                // - Never speeds up to "catch up" after a slow frame (`max(after)`).
                // - Never inserts an extra 16.67ms sleep after a slow frame (no 60 -> 30 FPS halving).
                // - Keeps audio pumped during the wait with 8 PPU slices per audio block.
                if self.fps_limit_60 && got_flip && !self.paused {
                    if let Some(sess) = &mut self.session {
                        const FRAME_PERIOD: std::time::Duration =
                            std::time::Duration::from_micros(16_667);
                        let cur_start = Instant::now();
                        self.next_frame_deadline =
                            (self.next_frame_deadline + FRAME_PERIOD).max(cur_start);
                        loop {
                            sess.service_audio_during_wait();
                            let cur = Instant::now();
                            if cur >= self.next_frame_deadline {
                                break;
                            }
                            let rem = self.next_frame_deadline - cur;
                            if rem > std::time::Duration::from_millis(5) {
                                sess.service_background_io_during_wait();
                                sess.service_audio_during_wait();
                            }
                            let cur2 = Instant::now();
                            if cur2 >= self.next_frame_deadline {
                                break;
                            }
                            let rem2 = self.next_frame_deadline - cur2;
                            if rem2 > std::time::Duration::from_millis(2) {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            } else {
                                std::hint::spin_loop();
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_none() || self.paused {
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + std::time::Duration::from_millis(16),
            ));
        } else {
            event_loop.set_control_flow(ControlFlow::Poll);
        }
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

pub fn run_windowed(elf_bytes: &[u8], cfg: &RunConfig) -> Result<(), String> {
    let mut session = EmulatorSession::new(elf_bytes, cfg).map_err(|e| e.to_string())?;
    session.enable_hw_vulkan(true);
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = AppWindow::new(Some(session), "PS3 Session".to_owned());
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}

pub fn run_launcher() -> Result<(), String> {
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = AppWindow::new(None, String::new());
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}
