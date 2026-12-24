//! Dynamic loader for compiled `cellforge-recomp` native DLLs.

use std::ffi::OsStr;
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

use cellforge_memory::MemoryBus;
use cellforge_ppu::PpuThreadState;
use windows_sys::Win32::Foundation::{FreeLibrary, HMODULE};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

type RunFn = unsafe extern "C" fn(state: *mut PpuThreadState, base: *mut u8, budget: i64) -> u64;
type InfoFn = unsafe extern "C" fn(text_start: *mut u32, text_end: *mut u32, func_count: *mut u32);

pub struct RecompModule {
    handle: HMODULE,
    run_fn: RunFn,
    pub text_start: u32,
    pub text_end: u32,
    pub func_count: u32,
}

unsafe impl Send for RecompModule {}
unsafe impl Sync for RecompModule {}

impl RecompModule {
    pub fn load(dll_path: &Path) -> Result<Self, String> {
        let wide: Vec<u16> = OsStr::new(dll_path)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return Err(format!(
                "LoadLibraryW failed for '{}' (Win32 error {})",
                dll_path.display(),
                std::io::Error::last_os_error()
            ));
        }

        let run_ptr = unsafe { GetProcAddress(handle, b"cellforge_recomp_run\0".as_ptr()) };
        let Some(run_ptr) = run_ptr else {
            unsafe { FreeLibrary(handle) };
            return Err("Missing export 'cellforge_recomp_run' in recompiled DLL".to_owned());
        };
        let run_fn: RunFn = unsafe { std::mem::transmute(run_ptr) };

        let mut text_start = 0u32;
        let mut text_end = 0u32;
        let mut func_count = 0u32;
        if let Some(info_ptr) = unsafe { GetProcAddress(handle, b"cellforge_recomp_info\0".as_ptr()) } {
            let info_fn: InfoFn = unsafe { std::mem::transmute(info_ptr) };
            unsafe { info_fn(&mut text_start, &mut text_end, &mut func_count) };
        }

        Ok(Self {
            handle,
            run_fn,
            text_start,
            text_end,
            func_count,
        })
    }

    /// Executes native recompiled x86-64 code starting at `state.pc` for up to `budget` PPU steps.
    /// Returns the number of PPU instructions executed (0 if `state.pc` is outside recompiled code
    /// or immediately hits a fallback instruction such as `sc`/VMX).
    ///
    /// # Safety
    /// Caller must hold `mem.with_batch_read_lock(...)` so PS3 memory mappings remain stable.
    #[inline]
    pub unsafe fn run(&self, state: &mut PpuThreadState, mem: &MemoryBus, budget: u64) -> u64 {
        let pc = state.pc as u32;
        if pc < self.text_start || pc >= self.text_end {
            return 0;
        }
        (self.run_fn)(state as *mut PpuThreadState, mem.jit_raw_ptrs().0, budget as i64)
    }
}

impl Drop for RecompModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { FreeLibrary(self.handle) };
        }
    }
}
