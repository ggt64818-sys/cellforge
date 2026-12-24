//! Parallel Clang compilation of generated C translation units into a native Windows DLL.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub fn find_clang() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("CELLFORGE_CLANG") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Ok(pb);
        }
    }
    let candidates = [
        PathBuf::from(r"C:\Program Files\LLVM\bin\clang.exe"),
        PathBuf::from(r"C:\Program Files (x86)\LLVM\bin\clang.exe"),
        PathBuf::from("clang.exe"),
        PathBuf::from("clang"),
    ];
    for c in candidates {
        if c.is_file() {
            return Ok(c);
        }
        if let Ok(out) = Command::new(&c).arg("--version").output() {
            if out.status.success() {
                return Ok(c);
            }
        }
    }
    Err("Could not find clang.exe (checked C:\\Program Files\\LLVM\\bin\\clang.exe and PATH)".to_owned())
}

pub fn compile_to_dll(
    out_dir: &Path,
    c_files: &[PathBuf],
    dll_path: &Path,
    opt_level: &str,
) -> Result<(), String> {
    let clang = find_clang()?;
    let jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(c_files.len().max(1));

    eprintln!(
        "[RECOMP] Compiling {} C units with {} ({opt_level}) using {jobs} threads...",
        c_files.len(),
        clang.display()
    );

    let obj_files: Vec<PathBuf> = c_files
        .iter()
        .map(|c| c.with_extension("obj"))
        .collect();

    let next_idx = Arc::new(AtomicUsize::new(0));
    let done_cnt = Arc::new(AtomicUsize::new(0));
    let first_err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let total = c_files.len();

    let mut handles = Vec::with_capacity(jobs);
    for _ in 0..jobs {
        let clang = clang.clone();
        let c_files = c_files.to_vec();
        let obj_files = obj_files.clone();
        let out_dir = out_dir.to_path_buf();
        let opt = opt_level.to_owned();
        let next_idx = Arc::clone(&next_idx);
        let done_cnt = Arc::clone(&done_cnt);
        let first_err = Arc::clone(&first_err);

        handles.push(std::thread::spawn(move || loop {
            if first_err.lock().unwrap().is_some() {
                break;
            }
            let i = next_idx.fetch_add(1, Ordering::Relaxed);
            if i >= c_files.len() {
                break;
            }
            let res = Command::new(&clang)
                .arg("-c")
                .arg(&opt)
                .arg("-march=native")
                .arg("-fno-strict-aliasing")
                .arg("-fno-math-errno")
                .arg("-fno-trapping-math")
                .arg("-Wno-unused-label")
                .arg("-Wno-unused-variable")
                .arg("-Wno-unused-parameter")
                .arg("-I")
                .arg(&out_dir)
                .arg(&c_files[i])
                .arg("-o")
                .arg(&obj_files[i])
                .output();
            match res {
                Ok(out) if out.status.success() => {
                    let d = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 8 == 0 || d == total {
                        eprintln!("[RECOMP] Compiled {d}/{total} units...");
                    }
                }
                Ok(out) => {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(format!(
                            "clang failed on {}:\n{}",
                            c_files[i].display(),
                            stderr
                        ));
                    }
                    break;
                }
                Err(e) => {
                    let mut guard = first_err.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(format!("Failed to launch clang: {e}"));
                    }
                    break;
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    if let Some(err) = first_err.lock().unwrap().take() {
        return Err(err);
    }

    // Write response file for linking (avoids Windows 32 KB command-line length limit)
    let rsp_path = out_dir.join("link_objs.rsp");
    let mut rsp = String::new();
    for obj in &obj_files {
        let s = obj.to_string_lossy().replace('\\', "/");
        rsp.push('"');
        rsp.push_str(&s);
        rsp.push_str("\"\n");
    }
    std::fs::write(&rsp_path, rsp).map_err(|e| format!("write rsp: {e}"))?;

    eprintln!("[RECOMP] Linking {} -> {} ...", obj_files.len(), dll_path.display());
    let link_out = Command::new(&clang)
        .arg("-shared")
        .arg(format!("@{}", rsp_path.display()))
        .arg("-o")
        .arg(dll_path)
        .output()
        .map_err(|e| format!("Failed to launch clang linker: {e}"))?;

    if !link_out.status.success() {
        return Err(format!(
            "clang link failed:\n{}",
            String::from_utf8_lossy(&link_out.stderr)
        ));
    }

    Ok(())
}
