use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use cellforge_app::{gui, run_elf_bytes, HaltReason, RunConfig};
use cellforge_loader::test_elf;
use clap::Parser;

#[derive(Debug, Parser)]
#[command(name = "cellforge", about = "CellForge PlayStation 3 Emulator (Phase 3B)")]
struct Cli {
    /// Path to a decrypted Big-Endian PPC64 PS3 ELF file
    #[arg(conflicts_with_all = ["demo", "demo_2d", "game_dir"])]
    elf: Option<PathBuf>,

    /// Path to an extracted PS3_GAME directory (auto-mounts /dev_bdvd and locates USRDIR/EBOOT.ELF)
    #[arg(long, conflicts_with_all = ["demo", "demo_2d"])]
    game_dir: Option<PathBuf>,

    /// Run built-in synthetic PS3 PPU Hello World ELF (headless)
    #[arg(long, conflicts_with = "demo_2d")]
    demo: bool,

    /// Run built-in interactive 2D PS3 graphics & cellPad demo in a Vulkan window
    #[arg(long)]
    demo_2d: bool,

    /// Force headless execution (no Vulkan window)
    #[arg(long)]
    headless: bool,

    /// Print PPU instruction and LV2 syscall trace to stderr
    #[arg(long)]
    trace: bool,

    /// Maximum number of PPU instructions to execute before halting (headless mode)
    #[arg(long, default_value_t = 1_000_000)]
    max_steps: u64,

    /// Stop cleanly in headless mode after N RSX display flips
    #[arg(long)]
    max_flips: Option<u64>,

    /// Host directory mounted at /dev_hdd0
    #[arg(long)]
    hdd0: Option<PathBuf>,

    /// Host directory mounted at /dev_bdvd
    #[arg(long)]
    bdvd: Option<PathBuf>,

    /// Path to a native DLL compiled by `cellforge-recomp`
    #[arg(long)]
    recomp: Option<PathBuf>,
}

fn load_standalone_game_config() -> Option<(PathBuf, Option<PathBuf>)> {
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let ini_path = exe_dir.join("cellforge_game.ini");
    let text = fs::read_to_string(&ini_path).ok()?;
    let mut game_dir: Option<PathBuf> = None;
    let mut recomp_dll: Option<PathBuf> = None;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "game_dir" => {
                    let p = PathBuf::from(val);
                    game_dir = Some(if p.is_absolute() { p } else { exe_dir.join(p) });
                }
                "recomp_dll" => {
                    let p = PathBuf::from(val);
                    recomp_dll = Some(if p.is_absolute() { p } else { exe_dir.join(p) });
                }
                _ => {}
            }
        }
    }
    Some((game_dir?, recomp_dll))
}

#[cfg(windows)]
struct WindowsRealtimeGuard;

#[cfg(windows)]
impl WindowsRealtimeGuard {
    fn enter() -> Self {
        #[link(name = "winmm")]
        extern "system" {
            fn timeBeginPeriod(uPeriod: u32) -> u32;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn SetPriorityClass(hProcess: *mut core::ffi::c_void, dwPriorityClass: u32) -> i32;
        }
        unsafe {
            // 1 ms Windows multimedia timer resolution so 60 Hz frame pacing never oversleeps 15.6 ms
            let _ = timeBeginPeriod(1);
            // ABOVE_NORMAL_PRIORITY_CLASS (0x8000): prevents background OS indexing from preempting frames
            let _ = SetPriorityClass(GetCurrentProcess(), 0x0000_8000);
        }
        Self
    }
}

#[cfg(windows)]
impl Drop for WindowsRealtimeGuard {
    fn drop(&mut self) {
        #[link(name = "winmm")]
        extern "system" {
            fn timeEndPeriod(uPeriod: u32) -> u32;
        }
        unsafe {
            let _ = timeEndPeriod(1);
        }
    }
}

fn main() -> ExitCode {
    #[cfg(windows)]
    let _rt_guard = WindowsRealtimeGuard::enter();
    let mut cli = Cli::parse();
    if cli.game_dir.is_none() && cli.elf.is_none() && !cli.demo && !cli.demo_2d {
        if let Some((gd, dll)) = load_standalone_game_config() {
            cli.game_dir = Some(gd);
            if cli.recomp.is_none() {
                cli.recomp = dll;
            }
        }
    }
    if let Some(ref dll) = cli.recomp {
        std::env::set_var("CELLFORGE_RECOMP_DLL", dll);
    }

    let mut auto_mounts: Vec<(String, PathBuf)> = Vec::new();

    let (elf_bytes, default_windowed) = if cli.demo {
        (test_elf::build_hello_world_elf(), false)
    } else if cli.demo_2d {
        (test_elf::build_demo_2d_elf(), true)
    } else if let Some(game_dir) = cli.game_dir {
        let ps3_game = if game_dir.join("USRDIR").exists() {
            game_dir.clone()
        } else if game_dir.join("PS3_GAME").join("USRDIR").exists() {
            game_dir.join("PS3_GAME")
        } else {
            game_dir.clone()
        };
        let bdvd_root = ps3_game.parent().unwrap_or(&ps3_game).to_path_buf();
        auto_mounts.push(("/dev_bdvd".to_owned(), bdvd_root));
        auto_mounts.push(("/app_home".to_owned(), ps3_game.clone()));
        if let Some(dev_flash) = cellforge_app::discover_dev_flash() {
            auto_mounts.push(("/dev_flash".to_owned(), dev_flash));
        }

        let candidate_elf = ps3_game.join("USRDIR").join("EBOOT.ELF");
        let candidate_bin = ps3_game.join("USRDIR").join("EBOOT.BIN");
        let target = if candidate_elf.exists() {
            candidate_elf
        } else {
            candidate_bin
        };
        eprintln!("[CELLFORGE] Loading PS3_GAME executable: {}", target.display());
        match fs::read(&target) {
            Ok(bytes) => (bytes, !cli.headless),
            Err(err) => {
                eprintln!("cellforge: failed to read '{}': {err}", target.display());
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(path) = cli.elf {
        match fs::read(&path) {
            Ok(bytes) => (bytes, !cli.headless),
            Err(err) => {
                eprintln!("cellforge: failed to read '{}': {err}", path.display());
                return ExitCode::FAILURE;
            }
        }
    } else if !cli.headless {
        match gui::run_launcher() {
            Ok(()) => return ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("cellforge: GUI/Vulkan launcher error: {err}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        eprintln!("cellforge: pass an ELF file, --game-dir <PS3_GAME>, --demo, or --demo-2d");
        return ExitCode::FAILURE;
    };

    let mut mounts = auto_mounts;
    if let Some(hdd0) = cli.hdd0 {
        mounts.push(("/dev_hdd0".to_owned(), hdd0));
    } else {
        let local_hdd0 = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("dev_hdd0")))
            .unwrap_or_else(|| PathBuf::from("dev_hdd0"));
        let _ = fs::create_dir_all(&local_hdd0);
        mounts.push(("/dev_hdd0".to_owned(), local_hdd0));
    }
    if let Some(bdvd) = cli.bdvd {
        mounts.push(("/dev_bdvd".to_owned(), bdvd));
    }

    let cfg = RunConfig {
        trace: cli.trace,
        max_steps: cli.max_steps,
        mounts,
        ..Default::default()
    };

    if default_windowed && !cli.headless {
        match gui::run_windowed(&elf_bytes, &cfg) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("cellforge: GUI/Vulkan error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(target_flips) = cli.max_flips {
        match cellforge_app::EmulatorSession::new(&elf_bytes, &cfg) {
            Ok(mut session) => {
                if std::env::var_os("CELLFORGE_HW_VULKAN").is_some()
                    || std::env::var_os("CELLFORGE_DUMP_FRAMES").is_some()
                    || std::env::var_os("CELLFORGE_DUMP_RANGE").is_some()
                {
                    session.enable_hw_vulkan(true);
                }
                let bench = std::env::var_os("CELLFORGE_BENCH").is_some();
                let mut bench_t0 = std::time::Instant::now();
                let mut bench_steps = 0u64;
                // Optional scripted pad input: CELLFORGE_AUTO_INPUT="1465:cross,1495:cross"
                let auto_inputs: Vec<(u64, String)> = std::env::var("CELLFORGE_AUTO_INPUT")
                    .ok()
                    .map(|s| {
                        s.split(',')
                            .filter_map(|p| {
                                let (f, b) = p.trim().split_once(':')?;
                                Some((f.parse::<u64>().ok()?, b.to_ascii_lowercase()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                let dump_frame_path = std::env::var("CELLFORGE_DUMP_FRAME").ok();
                let mut dump_targets: Vec<(u64, String)> = std::env::var("CELLFORGE_DUMP_FRAMES")
                    .ok()
                    .map(|s| {
                        s.split(',')
                            .filter_map(|tok| {
                                let (f, p) = tok.split_once(':')?;
                                Some((f.trim().parse::<u64>().ok()?, p.trim().to_owned()))
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                // Optional consecutive frame range: CELLFORGE_DUMP_RANGE="2500:2530:cutscene"
                if let Ok(rng) = std::env::var("CELLFORGE_DUMP_RANGE") {
                    let parts: Vec<&str> = rng.split(':').collect();
                    if parts.len() == 3 {
                        if let (Ok(a), Ok(b)) = (parts[0].trim().parse::<u64>(), parts[1].trim().parse::<u64>()) {
                            let prefix = parts[2].trim();
                            for f in a..=b {
                                dump_targets.push((f, format!("{prefix}_{f:05}.bmp")));
                            }
                        }
                    }
                }
                let mut offscreen_vk: Option<cellforge_rsx::offscreen::OffscreenVulkanRenderer> = None;
                let mut last_frame: Option<cellforge_rsx::PresentedFrame> = None;
                let check_flicker = std::env::var_os("CELLFORGE_CHECK_FLICKER").is_some();
                let scan_flicker: Option<(u64, u64)> = std::env::var("CELLFORGE_SCAN_FLICKER")
                    .ok()
                    .and_then(|s| {
                        let p: Vec<&str> = s.split(':').collect();
                        if p.len() == 2 {
                            Some((p[0].parse().ok()?, p[1].parse().ok()?))
                        } else {
                            None
                        }
                    });
                let mut prev_scan_rgba: Vec<u8> = Vec::new();
                let mut scan_flicker_hits = 0u32;
                let mut prev_draws = 0usize;
                let mut max_aud_peak = 0.0f32;
                let mut frame_ms_hist: Vec<f64> = Vec::with_capacity(4096);
                let pace_60hz = std::env::var_os("CELLFORGE_PACE_60HZ").is_some();
                if std::env::var_os("CELLFORGE_SIM_WASAPI").is_some() {
                    session.start_simulated_wasapi_output();
                }
                let mut next_deadline = std::time::Instant::now();
                let trace_lbp3_fsm = std::env::var_os("CELLFORGE_TRACE_LBP3_FSM").is_some();
                let mut prev_fsm = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32, String::new());
                let mut flips = 0u64;
                while flips < target_flips && session.steps < cfg.max_steps {
                    let t_flip = std::time::Instant::now();
                    let s_before = session.steps;
                    if !auto_inputs.is_empty() {
                        let input = session.input();
                        let press = |btn: &str| {
                            auto_inputs
                                .iter()
                                .any(|(f, b)| b == btn && flips >= *f && flips < *f + 5)
                        };
                        input.set_button(0, true, cellforge_input::buttons::CELL_PAD_CTRL_CROSS, press("cross"));
                        input.set_button(0, true, cellforge_input::buttons::CELL_PAD_CTRL_CIRCLE, press("circle"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_START, press("start"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_DOWN, press("down"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_RIGHT, press("right"));
                    }
                    if let Some(frame) = session.step_until_flip_or_budget(cfg.max_steps - session.steps) {
                        let flip_ms = t_flip.elapsed().as_secs_f64() * 1000.0;
                        flips += 1;
                        if trace_lbp3_fsm && flips >= 4560 {
                            let cur = session.read_lbp3_fsm();
                            if cur != prev_fsm {
                                eprintln!(
                                    "[LBP3-FSM f={flips}] 576={} 580={} 584={} 600={} 1068={} players={} msg={:?}",
                                    cur.0, cur.1, cur.2, cur.3, cur.4, cur.5, cur.6
                                );
                                prev_fsm = cur;
                            }
                        }
                        if flips >= 1800 {
                            frame_ms_hist.push(flip_ms);
                            if bench && flip_ms > 20.0 {
                                let (ntex, ndraws) = frame.hw_frame.as_ref().map(|h| (h.new_textures.len(), h.draws.len())).unwrap_or((0, 0));
                                let dsteps = session.steps - s_before;
                                let (ppu_s, _rsx_s, sys_s, spu_s, gcm_s, spu_j, vp_s, _, _) = session.take_bench_prof();
                                eprintln!(
                                    "[SPIKE f={flips}] {flip_ms:.2}ms ds={dsteps} draws={ndraws} new_tex={ntex} | acc(ppu={:.1}ms sys={:.1}ms spu={:.1}ms/{spu_j}j gcm={:.1}ms vp={:.1}ms)",
                                    ppu_s * 1000.0, sys_s * 1000.0, spu_s * 1000.0, gcm_s * 1000.0, vp_s * 1000.0
                                );
                            }
                        }
                        let cur_peak = session.audio_last_peak();
                        if cur_peak > max_aud_peak {
                            max_aud_peak = cur_peak;
                        }
                        if check_flicker {
                            if let Some(hw) = &frame.hw_frame {
                                let nd = hw.draws.len();
                                if flips >= 1400 && prev_draws >= 20 && nd < 10 {
                                    eprintln!(
                                        "[FLICKER f={flips}] draws={nd} (prev={prev_draws}) clear=({:.2},{:.2},{:.2})",
                                        hw.clear_color[0], hw.clear_color[1], hw.clear_color[2]
                                    );
                                }
                                prev_draws = nd;
                            }
                        }
                        if !dump_targets.is_empty() || scan_flicker.is_some() {
                            if let Some(hw) = &frame.hw_frame {
                                if offscreen_vk.is_none() && hw.width > 0 && hw.height > 0 {
                                    match cellforge_rsx::offscreen::OffscreenVulkanRenderer::new(hw.width, hw.height) {
                                        Ok(r) => offscreen_vk = Some(r),
                                        Err(e) => eprintln!("[OFFSCREEN-VK] init failed: {e}"),
                                    }
                                }
                                if let Some(vk) = offscreen_vk.as_mut() {
                                    let _ = vk.ingest_resources(hw);
                                    if let Some((sa, sb)) = scan_flicker {
                                        if flips >= sa && flips <= sb {
                                            if let Ok(rgba_frame) = vk.render_to_rgba(hw) {
                                                if prev_scan_rgba.len() == rgba_frame.rgba.len() {
                                                    let mut sum_diff: u64 = 0;
                                                    let mut sum_r: u64 = 0;
                                                    let mut sum_g: u64 = 0;
                                                    let mut sum_b: u64 = 0;
                                                    let step = 16;
                                                    let mut cnt = 0u64;
                                                    let px = &rgba_frame.rgba;
                                                    for i in (0..px.len()).step_by(4 * step) {
                                                        let dr = px[i].abs_diff(prev_scan_rgba[i]) as u64;
                                                        let dg = px[i + 1].abs_diff(prev_scan_rgba[i + 1]) as u64;
                                                        let db = px[i + 2].abs_diff(prev_scan_rgba[i + 2]) as u64;
                                                        sum_diff += dr + dg + db;
                                                        sum_r += px[i] as u64;
                                                        sum_g += px[i + 1] as u64;
                                                        sum_b += px[i + 2] as u64;
                                                        cnt += 1;
                                                    }
                                                    let avg_diff = (sum_diff as f64) / ((cnt * 3).max(1) as f64);
                                                    if avg_diff > 18.0 {
                                                        scan_flicker_hits += 1;
                                                        eprintln!(
                                                            "[SCAN-FLICKER f={flips}] avg_diff={avg_diff:.1} draws={} rgb=({:.0},{:.0},{:.0}) clear=({:.2},{:.2},{:.2})",
                                                            hw.draws.len(),
                                                            (sum_r as f64) / (cnt.max(1) as f64),
                                                            (sum_g as f64) / (cnt.max(1) as f64),
                                                            (sum_b as f64) / (cnt.max(1) as f64),
                                                            hw.clear_color[0],
                                                            hw.clear_color[1],
                                                            hw.clear_color[2],
                                                        );
                                                        if scan_flicker_hits <= 6 {
                                                            let _ = save_frame_bmp(&format!("flicker_{flips:05}.bmp"), &rgba_frame);
                                                        }
                                                    }
                                                }
                                                prev_scan_rgba = rgba_frame.rgba;
                                            }
                                        }
                                    }
                                    for (tf, path) in &dump_targets {
                                        if *tf == flips {
                                            match vk.render_to_rgba(hw) {
                                                Ok(rgba_frame) => {
                                                    if let Err(e) = save_frame_bmp(path, &rgba_frame) {
                                                        eprintln!("[OFFSCREEN-VK] Failed to save {path}: {e}");
                                                    } else {
                                                        eprintln!("[OFFSCREEN-VK] Dumped f={flips} {}x{} ({} draws) -> {path}", rgba_frame.width, rgba_frame.height, hw.draws.len());
                                                    }
                                                }
                                                Err(e) => eprintln!("[OFFSCREEN-VK] render failed at f={flips}: {e}"),
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if pace_60hz && flips >= 1800 {
                            const FRAME_PERIOD: std::time::Duration =
                                std::time::Duration::from_micros(16_667);
                            let cur_start = std::time::Instant::now();
                            next_deadline = (next_deadline + FRAME_PERIOD).max(cur_start);
                            loop {
                                session.service_audio_during_wait();
                                let cur = std::time::Instant::now();
                                if cur >= next_deadline {
                                    break;
                                }
                                let rem = next_deadline - cur;
                                if rem > std::time::Duration::from_millis(5) {
                                    session.service_background_io_during_wait();
                                    session.service_audio_during_wait();
                                }
                                let cur2 = std::time::Instant::now();
                                if cur2 >= next_deadline {
                                    break;
                                }
                                let rem2 = next_deadline - cur2;
                                if rem2 > std::time::Duration::from_millis(2) {
                                    std::thread::sleep(std::time::Duration::from_millis(1));
                                } else {
                                    std::hint::spin_loop();
                                }
                            }
                        }
                        if dump_frame_path.is_some() && flips >= target_flips {
                            last_frame = Some(frame);
                        }
                        if bench && (flips % 50 == 0 || flips == 1 || flips == 1500 || flips == 2350 || flips == 2400) {
                            let dt = bench_t0.elapsed().as_secs_f64();
                            let ds = session.steps - bench_steps;
                            let mips = (ds as f64) / (dt * 1e6).max(1e-9);
                            let (ppu_s, rsx_s, sys_s, spu_s, gcm_s, spu_jobs, vp_s, rec_s, dma_s) = session.take_bench_prof();
                            let (aud_blks, aud_max_life, aud_on) = session.audio_stats();
                            let aud_last = session.audio_last_peak();
                            eprintln!(
                                "[BENCH f={flips}] dt={dt:.3}s ds={ds} mips={mips:.1} draws={} aud=(on={aud_on},blks={aud_blks},win_max={max_aud_peak:.4},last={aud_last:.4},life={aud_max_life:.4}) (ppu={ppu_s:.3}s rsx={rsx_s:.3}s sys={sys_s:.3}s | spu={spu_s:.3}s/{spu_jobs}j gcm={gcm_s:.3}s [vp={vp_s:.3}s rec={rec_s:.3}s dma={dma_s:.3}s])",
                                session.rsx_stats().draw_calls
                            );
                            max_aud_peak = 0.0;
                            bench_t0 = std::time::Instant::now();
                            bench_steps = session.steps;
                        }
                    } else if session.halted.is_some() {
                        break;
                    }
                }
                if let (Some(path), Some(frame)) = (dump_frame_path, last_frame) {
                    if let Some(hw) = &frame.hw_frame {
                        eprintln!(
                            "[DUMP-HW] {}x{} clear={:?} draws={} cpu_verts={} gpu_data={} new_tex={}",
                            hw.width, hw.height, hw.clear_color, hw.draws.len(), hw.vertices.len(), hw.gpu_data.len(), hw.new_textures.len()
                        );
                        for (i, d) in hw.draws.iter().take(25).enumerate() {
                            eprintln!(
                                "  [D#{i}] kind={:?} blend={:?} dt={} dw={} tex={:?}",
                                d.kind, d.blend, d.depth_test, d.depth_write,
                                d.tex_key.map(|t| (t.offset, t.width, t.height, t.format, t.remap))
                            );
                        }
                    } else if let Err(e) = save_frame_bmp(&path, &frame) {
                        eprintln!("[CELLFORGE] Failed to dump frame to {path}: {e}");
                    } else {
                        eprintln!("[CELLFORGE] Dumped {}x{} frame to {path}", frame.width, frame.height);
                    }
                }
                print!("{}", session.tty_output());
                if !frame_ms_hist.is_empty() {
                    let mut sorted = frame_ms_hist.clone();
                    sorted.sort_by(|a, b| a.total_cmp(b));
                    let n = sorted.len();
                    let avg = sorted.iter().sum::<f64>() / (n as f64);
                    let p50 = sorted[n / 2];
                    let p95 = sorted[(n * 95) / 100];
                    let p99 = sorted[(n * 99) / 100];
                    let max = sorted[n - 1];
                    let over16 = sorted.iter().filter(|&&m| m > 16.667).count();
                    eprintln!(
                        "[FRAME-STATS f>=1800 n={n}] avg={avg:.2}ms p50={p50:.2}ms p95={p95:.2}ms p99={p99:.2}ms max={max:.2}ms (>16.67ms: {over16}/{n})"
                    );
                }
                let stats = session.rsx_stats();
                let (a_blks, a_peak, a_on) = session.audio_stats();
                let (a_active, a_drops, a_clicks, a_max_zrun) = session.audio_qa_stats();
                let a_underruns = session.audio_wasapi_underruns();
                eprintln!(
                    "[AUDIO-QA] total_blks={a_blks} active={a_active} zero_dropouts={a_drops} max_zero_run={a_max_zrun} boundary_clicks={a_clicks} wasapi_underruns={a_underruns} max_peak={a_peak:.4}"
                );
                session.save_audio_wav();
                eprintln!(
                    "[CELLFORGE] Completed {flips}/{target_flips} flips in {} steps (RSX FIFO cmds: {}, draws: {}, verts: {}, audio: on={a_on} blks={a_blks} peak={a_peak:.4}, halt: {:?})",
                    session.steps, stats.fifo_commands, stats.draw_calls, stats.drawn_vertices, session.halted
                );
                eprint!("{}", session.diagnostic_summary());
                return if flips >= target_flips {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            Err(err) => {
                eprintln!("cellforge: ELF load error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    match run_elf_bytes(&elf_bytes, &cfg) {
        Ok(res) => {
            print!("{}", res.tty_output);
            match res.halt_reason {
                HaltReason::ProcessExit(code) => {
                    if cli.trace {
                        eprintln!(
                            "[CELLFORGE] Process exited with code {code} in {} steps",
                            res.steps
                        );
                    }
                    if code == 0 {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                other => {
                    eprintln!("[CELLFORGE] Halted after {} steps: {other:?}", res.steps);
                    ExitCode::FAILURE
                }
            }
        }
        Err(err) => {
            eprintln!("cellforge: ELF load error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn save_frame_bmp(path: &str, frame: &cellforge_rsx::PresentedFrame) -> std::io::Result<()> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let row_bytes = w * 3;
    let pad = (4 - (row_bytes % 4)) % 4;
    let img_size = (row_bytes + pad) * h;
    let file_size = 54 + img_size;
    let mut out = Vec::with_capacity(file_size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(-(h as i32)).to_le_bytes()); // top-down
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(img_size as u32).to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&2835u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for y in 0..h {
        let base = y * w * 4;
        for x in 0..w {
            let i = base + x * 4;
            if i + 2 < frame.rgba.len() {
                out.push(frame.rgba[i + 2]); // B
                out.push(frame.rgba[i + 1]); // G
                out.push(frame.rgba[i]);     // R
            } else {
                out.extend_from_slice(&[0, 0, 0]);
            }
        }
        for _ in 0..pad {
            out.push(0);
        }
    }
    fs::write(path, out)
}
