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
}

fn main() -> ExitCode {
    let cli = Cli::parse();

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
        let local_hdd0 = PathBuf::from("dev_hdd0");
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
                if std::env::var_os("CELLFORGE_HW_VULKAN").is_some() {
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

                let mut flips = 0u64;
                while flips < target_flips && session.steps < cfg.max_steps {
                    if !auto_inputs.is_empty() {
                        let input = session.input();
                        let press = |btn: &str| {
                            auto_inputs
                                .iter()
                                .any(|(f, b)| b == btn && flips >= *f && flips < *f + 5)
                        };
                        input.set_button(0, true, cellforge_input::buttons::CELL_PAD_CTRL_CROSS, press("cross"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_START, press("start"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_DOWN, press("down"));
                        input.set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_RIGHT, press("right"));
                    }
                    if session.step_until_flip_or_budget(cfg.max_steps - session.steps).is_some() {
                        flips += 1;
                        if bench && (flips % 50 == 0 || flips == 1 || flips == 1500 || flips == 2350 || flips == 2400) {
                            let dt = bench_t0.elapsed().as_secs_f64();
                            let ds = session.steps - bench_steps;
                            let mips = (ds as f64) / (dt * 1e6).max(1e-9);
                            let (ppu_s, rsx_s, sys_s, spu_s, gcm_s, spu_jobs, vp_s, rec_s, dma_s) = session.take_bench_prof();
                            eprintln!(
                                "[BENCH f={flips}] dt={dt:.3}s ds={ds} mips={mips:.1} draws={} (ppu={ppu_s:.3}s rsx={rsx_s:.3}s sys={sys_s:.3}s | spu={spu_s:.3}s/{spu_jobs}j gcm={gcm_s:.3}s [vp={vp_s:.3}s rec={rec_s:.3}s dma={dma_s:.3}s])",
                                session.rsx_stats().draw_calls
                            );
                            bench_t0 = std::time::Instant::now();
                            bench_steps = session.steps;
                        }
                    } else if session.halted.is_some() {
                        break;
                    }
                }
                print!("{}", session.tty_output());
                let stats = session.rsx_stats();
                let (a_blks, a_peak, a_on) = session.audio_stats();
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
