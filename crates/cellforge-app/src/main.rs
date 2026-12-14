use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use cellforge_app::{run_elf_bytes, HaltReason, RunConfig};
use cellforge_loader::test_elf;
use clap::Parser;

#[derive(Debug, Parser)]
#[command(name = "cellforge", about = "CellForge PlayStation 3 Emulator (Phase 1)")]
struct Cli {
    /// Path to a decrypted Big-Endian PPC64 PS3 ELF file
    #[arg(conflicts_with = "demo")]
    elf: Option<PathBuf>,

    /// Run built-in synthetic PS3 PPU Hello World ELF
    #[arg(long)]
    demo: bool,

    /// Print PPU instruction and LV2 syscall trace to stderr
    #[arg(long)]
    trace: bool,

    /// Maximum number of PPU instructions to execute before halting
    #[arg(long, default_value_t = 1_000_000)]
    max_steps: u64,

    /// Host directory mounted at /dev_hdd0
    #[arg(long)]
    hdd0: Option<PathBuf>,

    /// Host directory mounted at /dev_bdvd
    #[arg(long)]
    bdvd: Option<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    let elf_bytes = if cli.demo {
        test_elf::build_hello_world_elf()
    } else if let Some(path) = cli.elf {
        match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) => {
                eprintln!("cellforge: failed to read '{}': {err}", path.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        eprintln!("cellforge: pass an ELF file path or --demo");
        return ExitCode::FAILURE;
    };

    let mut mounts = Vec::new();
    if let Some(hdd0) = cli.hdd0 {
        mounts.push(("/dev_hdd0".to_owned(), hdd0));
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
