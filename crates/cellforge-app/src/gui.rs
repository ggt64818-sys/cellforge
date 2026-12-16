//! Interactive `winit` + Vulkan (`ash`) + `egui` debugger window for CellForge PS3.

use std::sync::Arc;
use std::time::Instant;

use cellforge_input::buttons;
use cellforge_rsx::vulkan::VulkanRenderer;
use cellforge_rsx::PresentedFrame;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::{EmulatorSession, RunConfig};

struct AppWindow {
    session: EmulatorSession,
    window: Option<Arc<Window>>,
    renderer: Option<VulkanRenderer>,
    egui_ctx: egui::Context,
    latest_frame: Option<PresentedFrame>,
    show_debugger: bool,
    paused: bool,
    step_once: bool,
    last_frame_time: Instant,
    fps_smooth: f32,
}

impl AppWindow {
    fn new(session: EmulatorSession) -> Self {
        Self {
            session,
            window: None,
            renderer: None,
            egui_ctx: egui::Context::default(),
            latest_frame: None,
            show_debugger: true,
            paused: false,
            step_once: false,
            last_frame_time: Instant::now(),
            fps_smooth: 60.0,
        }
    }

    fn handle_key(&mut self, code: KeyCode, pressed: bool) {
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
        let input = self.session.input();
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
            KeyCode::Space | KeyCode::KeyZ => {
                input.set_button(0, true, buttons::CELL_PAD_CTRL_CROSS, pressed)
            }
            KeyCode::KeyX => input.set_button(0, true, buttons::CELL_PAD_CTRL_CIRCLE, pressed),
            KeyCode::Enter => input.set_button(0, false, buttons::CELL_PAD_CTRL_START, pressed),
            _ => {}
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
                self.session.input().clear_all_buttons(0);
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
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        ..
                    },
                ..
            } => {
                let pressed = state == ElementState::Pressed;
                if pressed && code == KeyCode::Escape {
                    event_loop.exit();
                    return;
                }
                self.handle_key(code, pressed);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame_time).as_secs_f32().max(0.0001);
                self.last_frame_time = now;
                self.fps_smooth = self.fps_smooth * 0.9 + (1.0 / dt) * 0.1;

                // Advance PS3 emulation
                if !self.paused {
                    if let Some(frame) = self.session.step_until_flip_or_budget(1_200_000) {
                        self.latest_frame = Some(frame);
                    }
                } else if self.step_once {
                    self.step_once = false;
                    self.session.step_one();
                    if let Some(frame) = self.session.take_latest_frame() {
                        self.latest_frame = Some(frame);
                    }
                }

                // Build egui debugger overlay
                let size = self.window.as_ref().unwrap().inner_size();
                let screen_size = [size.width.max(1) as f32, size.height.max(1) as f32];
                let raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(screen_size[0], screen_size[1]),
                    )),
                    ..Default::default()
                };
                let show_dbg = self.show_debugger;
                let paused = self.paused;
                let fps = self.fps_smooth;
                let steps = self.session.steps;
                let rsx_stats = self.session.rsx_stats();
                let pad = self.session.input().get_state(0);
                let ppu_snap = self.session.current_ppu_state().cloned();
                let halted_str = self
                    .session
                    .halted
                    .as_ref()
                    .map(|h| format!("HALTED: {h:?}"));
                let gpu_name = self
                    .renderer
                    .as_ref()
                    .map(|r| r.device_name().to_owned())
                    .unwrap_or_default();

                let full_output = self.egui_ctx.run(raw_input, |ctx| {
                    if !show_dbg {
                        return;
                    }
                    egui::Window::new("CellForge PS3 Debugger (F1)")
                        .default_pos(egui::pos2(12.0, 12.0))
                        .resizable(false)
                        .show(ctx, |ui| {
                            ui.label(format!("GPU: {gpu_name}"));
                            ui.label(format!(
                                "FPS: {:.1} | State: {}",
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
                            ui.label(format!(
                                "Pad0: d1=0x{:04X} d2=0x{:04X}",
                                pad.digital1, pad.digital2
                            ));
                            if let Some(h) = &halted_str {
                                ui.colored_label(egui::Color32::LIGHT_RED, h);
                            }
                            ui.separator();
                            if let Some(st) = &ppu_snap {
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
                            ui.small("Controls: WASD / Arrows = D-Pad | Space = Cross | Esc = Quit");
                        });
                });

                let primitives = self
                    .egui_ctx
                    .tessellate(full_output.shapes, full_output.pixels_per_point);

                if let Some(renderer) = &mut self.renderer {
                    let _ = renderer.render_frame(
                        self.latest_frame.as_ref(),
                        &primitives,
                        &full_output.textures_delta,
                        screen_size,
                    );
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

pub fn run_windowed(elf_bytes: &[u8], cfg: &RunConfig) -> Result<(), String> {
    let session = EmulatorSession::new(elf_bytes, cfg).map_err(|e| e.to_string())?;
    let event_loop = EventLoop::new().map_err(|e| e.to_string())?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = AppWindow::new(session);
    event_loop.run_app(&mut app).map_err(|e| e.to_string())
}
