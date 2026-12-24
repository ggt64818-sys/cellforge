pub mod gui;

use std::path::PathBuf;

use cellforge_input::InputManager;
use cellforge_loader::{load_elf64, prx, LoaderError};
use cellforge_lv2::{Lv2Kernel, ScheduleState, SyscallOutcome};
use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE, STACK_BASE};
use cellforge_ppu::{PpuBackend, PpuInterpreter, PpuJit, PpuThreadState, StepOutcome};
use cellforge_rsx::{PresentedFrame, RsxStats};

const STACK_SIZE: u32 = 0x10_0000; // 1 MiB PPU main thread stack
const TLS_BASE: u32 = 0x2F00_0000;
const ARGS_BASE: u32 = 0x2F80_0000;
const DEFAULT_SLICE: u64 = 32768;

#[derive(Debug, Clone)]
pub struct RunConfig {
    pub trace: bool,
    pub max_steps: u64,
    pub slice_instructions: u64,
    pub mounts: Vec<(String, PathBuf)>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            trace: false,
            max_steps: 1_000_000,
            slice_instructions: DEFAULT_SLICE,
            mounts: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HaltReason {
    ProcessExit(i32),
    AllThreadsExited,
    Deadlock,
    MaxStepsReached,
    UnimplementedOpcode { pc: u64, opcode: u32 },
    UnhandledSyscall { pc: u64, number: u64 },
    MemoryFault { pc: u64, err: MemoryError },
    Trap { pc: u64 },
}

#[derive(Debug, Clone)]
pub struct RunResult {
    pub exit_code: Option<i32>,
    pub steps: u64,
    pub tty_output: String,
    pub halt_reason: HaltReason,
}

pub struct EmulatorSession {
    mem: std::sync::Arc<MemoryBus>,
    kernel: Lv2Kernel,
    ppu: PpuInterpreter,
    jit: Option<PpuJit>,
    recomp: Option<cellforge_recomp::RecompModule>,
    trace: bool,
    bench_prof: bool,
    prof_ppu_ns: u64,
    prof_rsx_ns: u64,
    prof_sys_ns: u64,
    slice_limit: u64,
    slice_used: u64,
    last_poll_step: u64,
    last_audio_mix: std::time::Instant,
    pub steps: u64,
    pub halted: Option<HaltReason>,
}

impl EmulatorSession {
    pub fn new(elf_bytes: &[u8], cfg: &RunConfig) -> Result<Self, LoaderError> {
        let mem = std::sync::Arc::new(MemoryBus::new()?);
        let image = load_elf64(elf_bytes, &mem)?;
        mem.map_region(STACK_BASE, STACK_SIZE)?;

        let mut kernel = Lv2Kernel::new();
        kernel.set_async_spurs_mem(std::sync::Arc::clone(&mem));
        for (prefix, host_root) in &cfg.mounts {
            kernel.vfs.mount(prefix, host_root.clone());
        }
        kernel.hle.install_default_stubs(&mem)?;

        // Automatically link PS3 PRX NID imports if PT_PROC_PRXPARAM was present
        if !image.imports.is_empty() {
            let mut resolved = 0usize;
            let mut unresolved = 0usize;
            for module in &image.imports {
                for func in &module.functions {
                    let opd_addr = if let Some(opd) = kernel.hle.lookup_opd_addr(&module.name, func.nid) {
                        resolved += 1;
                        opd
                    } else {
                        unresolved += 1;
                        kernel
                            .hle
                            .register_unresolved_stub(&mem, &module.name, func.nid)?
                    };
                    mem.write_u32(func.fstub_slot_addr, opd_addr)?;
                }
            }
            if cfg.trace {
                eprintln!(
                    "[CELLFORGE] PRX auto-link: {resolved} resolved, {unresolved} stubbed"
                );
            }
        }

        let main_tid =
            kernel.spawn_main_thread(image.entry_pc, image.entry_toc, STACK_BASE, STACK_SIZE);

        // Set up PS3 _start arguments (argc, argv, envp) and thread/TLS handoff registers
        if !mem.is_mapped(ARGS_BASE, PAGE_SIZE) {
            mem.map_region(ARGS_BASE, PAGE_SIZE)?;
        }
        let prog_name_addr = ARGS_BASE + 0x100;
        let envp_addr = ARGS_BASE + 0x040;
        mem.write_bytes(prog_name_addr, b"/app_home/EBOOT.ELF\0")?;
        mem.write_u64(ARGS_BASE, u64::from(prog_name_addr))?;
        mem.write_u64(ARGS_BASE + 8, 0)?;
        mem.write_u64(envp_addr, 0)?;
        if let Some(t) = kernel.threads.threads.get_mut(&main_tid) {
            t.state.gpr[3] = 1; // argc
            t.state.gpr[4] = u64::from(ARGS_BASE); // argv
            t.state.gpr[5] = u64::from(envp_addr); // envp
            t.state.gpr[6] = 0;
            t.state.gpr[7] = main_tid;
            t.state.gpr[12] = u64::from(image.malloc_pagesize);
        }

        // Initialize PowerPC64 TLS pointer (r13) if PT_TLS segment is present
        if let Some(tls) = image.tls {
            kernel.tls_vaddr = tls.vaddr;
            kernel.tls_file_size = tls.file_size;
            kernel.tls_mem_size = tls.mem_size;
            kernel.next_tls_addr = TLS_BASE;
            if let Some(main_r13) = kernel.alloc_thread_tls(&mem) {
                if let Some(t) = kernel.threads.threads.get_mut(&main_tid) {
                    t.state.gpr[8] = u64::from(tls.vaddr);
                    t.state.gpr[9] = u64::from(tls.file_size);
                    t.state.gpr[10] = u64::from(tls.mem_size);
                    t.state.gpr[13] = main_r13;
                }
            }
        }
        let _ = prx::PT_PROC_PRXPARAM;

        let recomp = if let Some(dll_path) = std::env::var_os("CELLFORGE_RECOMP_DLL") {
            let p = std::path::PathBuf::from(dll_path);
            match cellforge_recomp::RecompModule::load(&p) {
                Ok(m) => {
                    eprintln!(
                        "[RECOMP] Loaded native DLL '{}' ({} funcs, .text 0x{:08X}..0x{:08X})",
                        p.display(),
                        m.func_count,
                        m.text_start,
                        m.text_end
                    );
                    Some(m)
                }
                Err(e) => {
                    eprintln!("[RECOMP] Failed to load '{}': {e}", p.display());
                    None
                }
            }
        } else {
            None
        };

        let jit = if recomp.is_some() || std::env::var_os("CELLFORGE_NO_JIT").is_some() {
            None
        } else {
            Some(PpuJit::new())
        };

        Ok(Self {
            mem,
            kernel,
            ppu: PpuInterpreter,
            jit,
            recomp,
            trace: cfg.trace,
            bench_prof: std::env::var_os("CELLFORGE_BENCH").is_some(),
            prof_ppu_ns: 0,
            prof_rsx_ns: 0,
            prof_sys_ns: 0,
            slice_limit: cfg.slice_instructions.max(1),
            slice_used: 0,
            last_poll_step: 0,
            last_audio_mix: std::time::Instant::now(),
            steps: 0,
            halted: None,
        })
    }

    pub fn input(&self) -> InputManager {
        self.kernel.input.clone()
    }

    pub fn take_latest_frame(&mut self) -> Option<PresentedFrame> {
        self.kernel.rsx.take_latest_frame()
    }

    pub fn rsx_stats(&self) -> RsxStats {
        self.kernel.rsx.stats
    }

    pub fn read_lbp3_fsm(&self) -> (u32, u32, u32, u32, u32, u32, String) {
        let t22 = 0x00EE_3940u32;
        let s576 = self.mem.read_u32(t22 + 576).unwrap_or(0);
        let s580 = self.mem.read_u32(t22 + 580).unwrap_or(0);
        let s584 = self.mem.read_u32(t22 + 584).unwrap_or(0);
        let s600 = self.mem.read_u32(t22 + 600).unwrap_or(0);
        let s1068 = self.mem.read_u32(t22 + 1068).unwrap_or(0);
        let g = self.mem.read_u32(0x00EA_3C20).unwrap_or(0);
        let n_players = if g != 0 { self.mem.read_u32(g.wrapping_add(740)).unwrap_or(0xFFFF) } else { 0xFFFF };
        // Read UTF-16BE string from 0x00F0D010 (error/status message passed to fn_0028CEDC)
        let mut msg = String::new();
        for i in 0..48u32 {
            let ch = self.mem.read_u16(0x00F0_D010 + i * 2).unwrap_or(0);
            if ch == 0 { break; }
            if let Some(c) = char::from_u32(ch as u32) {
                msg.push(c);
            }
        }
        (s576, s580, s584, s600, s1068, n_players, msg)
    }

    pub fn enable_hw_vulkan(&mut self, enable: bool) {
        self.kernel.rsx.hw_vulkan = enable;
    }

    pub fn set_bench_prof(&mut self, enable: bool) {
        self.bench_prof = enable;
        self.kernel.bench_prof = enable;
    }

    /// Returns `(ppu_s, rsx_s, sys_s, spu_s, gcm_s, spu_jobs, vp_s, rec_s, dma_s)` accumulated since last call.
    pub fn take_bench_prof(&mut self) -> (f64, f64, f64, f64, f64, u64, f64, f64, f64) {
        let res = (
            self.prof_ppu_ns as f64 * 1e-9,
            self.prof_rsx_ns as f64 * 1e-9,
            self.prof_sys_ns as f64 * 1e-9,
            self.kernel.prof_spu_ns as f64 * 1e-9,
            self.kernel.prof_gcm_ns as f64 * 1e-9,
            self.kernel.prof_spu_jobs,
            self.kernel.rsx.prof_vp_ns as f64 * 1e-9,
            self.kernel.rsx.prof_raster_ns as f64 * 1e-9,
            self.kernel.rsx.prof_blit_ns as f64 * 1e-9,
        );
        self.prof_ppu_ns = 0;
        self.prof_rsx_ns = 0;
        self.prof_sys_ns = 0;
        self.kernel.prof_spu_ns = 0;
        self.kernel.prof_gcm_ns = 0;
        self.kernel.prof_spu_jobs = 0;
        self.kernel.rsx.prof_vp_ns = 0;
        self.kernel.rsx.prof_raster_ns = 0;
        self.kernel.rsx.prof_blit_ns = 0;
        res
    }

    pub fn diagnostic_summary(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Threads ({}):\n",
            self.kernel.threads.threads.len()
        ));
        let mut tids: Vec<_> = self.kernel.threads.threads.keys().copied().collect();
        tids.sort_unstable();
        for tid in tids {
            let t = &self.kernel.threads.threads[&tid];
            out.push_str(&format!(
                "  tid={tid} status={:?} PC=0x{:08X} LR=0x{:08X} r3=0x{:X} r4=0x{:X} r5=0x{:X}\n",
                t.status, t.state.pc, t.state.lr, t.state.gpr[3], t.state.gpr[4], t.state.gpr[5]
            ));
            if tid == 1 && (0x0092_78B0..=0x0092_7940).contains(&t.state.pc) {
                let r9 = t.state.gpr[9] as u32;
                let r5 = t.state.gpr[5] as u32;
                if r9 != 0 && self.mem.is_mapped(r9, 16) {
                    let mut h = [0u16; 8];
                    for i in 0..8 {
                        h[i] = self.mem.read_u16(r9 + (i as u32) * 2).unwrap_or(0);
                    }
                    out.push_str(&format!(
                        "  [WWS-WAIT] r9=0x{r9:08X} want={r5} slots={h:?}\n"
                    ));
                }
            }
            if tid == 1 && t.state.pc == 0x00D0_B714 {
                if self.mem.is_mapped(0x27BA_9580, 0x60) {
                    let mut w = [0u32; 24];
                    for i in 0..24 {
                        w[i] = self.mem.read_u32(0x27BA_9580 + (i as u32) * 4).unwrap_or(0);
                    }
                    out.push_str(&format!(
                        "  [TS-DUMP] run={:08X} rdy={:08X} prdy={:08X} en={:08X} sig={:08X} wait={:08X}\n",
                        w[0], w[4], w[8], w[12], w[16], w[20]
                    ));
                }
                let bar = self.mem.read_u32(0x00EF_F018).unwrap_or(0);
                if bar != 0 && self.mem.is_mapped(bar, 0x30) {
                    let mut b = [0u32; 12];
                    for i in 0..12 {
                        b[i] = self.mem.read_u32(bar + (i as u32) * 4).unwrap_or(0);
                    }
                    out.push_str(&format!(
                        "  [BAR-DUMP] @0x{bar:08X}: {:08X} {:08X} {:08X} {:08X} | {:08X} {:08X} {:08X} {:08X} | {:08X} {:08X}\n",
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]
                    ));
                }
            }
            if self.halted.is_some() && tid == 1 {
                let g = &t.state.gpr;
                out.push_str(&format!(
                    "  [FAULT-GPR] r9=0x{:X} r10=0x{:X} r11=0x{:X} r12=0x{:X} r26=0x{:X} r27=0x{:X} r28=0x{:X} r29=0x{:X} r30=0x{:X} r31=0x{:X}\n",
                    g[9], g[10], g[11], g[12], g[26], g[27], g[28], g[29], g[30], g[31]
                ));
                let r5 = g[5] as u32;
                let base = r5.saturating_sub(0x74);
                if self.mem.is_mapped(base, 0x90) {
                    let mut vals = Vec::new();
                    for off in (0..0x80).step_by(4) {
                        vals.push(format!("{:08X}", self.mem.read_u32(base + off).unwrap_or(0)));
                    }
                    out.push_str(&format!("  [FAULT-MEM] 0x{base:08X}: {}\n", vals.join(" ")));
                }
            }
            if tid == 2 && self.mem.is_mapped(0x00EC_2270, 0x100) {
                let b_load = self.mem.read_u8(0x00E6_A150).unwrap_or(0xFF);
                let obj = 0x00EC_2270u32;
                let mut st = [0u32; 24];
                for (i, s) in st.iter_mut().enumerate() {
                    *s = self.mem.read_u32(obj.wrapping_add(0x68 + (i as u32) * 4)).unwrap_or(0xDEAD);
                    if *s == 2 {
                        let f_opd = self.mem.read_u32(obj.wrapping_add(0xC8 + (i as u32) * 8)).unwrap_or(0);
                        let f_pc = self.mem.read_u32(f_opd).unwrap_or(0);
                        let f_ctx = self.mem.read_u32(obj.wrapping_add(0xCC + (i as u32) * 8)).unwrap_or(0);
                        out.push_str(&format!("    [LBP3-TASK#{i}] IN_PROGRESS opd=0x{f_opd:08X} pc=0x{f_pc:08X} ctx=0x{f_ctx:08X}\n"));
                    }
                }
                let t22_obj = self.mem.read_u32(obj.wrapping_add(20)).unwrap_or(0);
                let t22_576 = self.mem.read_u32(t22_obj.wrapping_add(576)).unwrap_or(0xDEAD);
                let t22_580 = self.mem.read_u32(t22_obj.wrapping_add(580)).unwrap_or(0xDEAD);
                let t22_584 = self.mem.read_u32(t22_obj.wrapping_add(584)).unwrap_or(0xDEAD);
                let t22_588 = f32::from_bits(self.mem.read_u32(t22_obj.wrapping_add(588)).unwrap_or(0));
                let t22_600 = self.mem.read_u32(t22_obj.wrapping_add(600)).unwrap_or(0xDEAD);
                let t22_1020 = self.mem.read_u32(t22_obj.wrapping_add(1020)).unwrap_or(0xDEAD);
                let t22_1015 = self.mem.read_u8(t22_obj.wrapping_add(1015)).unwrap_or(0xFF);
                let t22_1016 = self.mem.read_u8(t22_obj.wrapping_add(1016)).unwrap_or(0xFF);
                let cfg_ptr = self.mem.read_u32(obj.wrapping_add(84)).unwrap_or(0);
                let _cfg_148 = if cfg_ptr != 0 { f32::from_bits(self.mem.read_u32(cfg_ptr.wrapping_add(148)).unwrap_or(0)) } else { -1.0 };
                let c60 = self.mem.read_u32(obj.wrapping_add(60)).unwrap_or(0);
                let mut c60_w = [0u32; 8];
                for (i, w) in c60_w.iter_mut().enumerate() {
                    *w = self.mem.read_u32(c60.wrapping_add((i as u32) * 4)).unwrap_or(0);
                }
                let peer_ip = self.mem.read_u32(0x28E6_7AE0 + 48).unwrap_or(0xDEAD);
                let peer_port = self.mem.read_u16(0x28E6_7AE0 + 52).unwrap_or(0xDEAD);
                let peer_ts = self.mem.read_u64(0x28E6_7AE0 + 296).unwrap_or(0xDEAD);
                let g_ip0 = self.mem.read_u32(0x00F8_3800).unwrap_or(0xDEAD);
                let g_ip4 = self.mem.read_u32(0x00F8_3804).unwrap_or(0xDEAD);
                out.push_str(&format!(
                    "    [LBP3-WAIT] *0x00E6A150={b_load} obj=0x{obj:08X} t22=0x{t22_obj:08X} (+576={t22_576}, +580={t22_580}, +584={t22_584}, +588={t22_588:.3}, +600={t22_600}, +1015={t22_1015}, +1016={t22_1016}, +1020={t22_1020}) peer(ip=0x{peer_ip:08X},port=0x{peer_port:04X},ts={peer_ts}) g_ip=(0x{g_ip0:08X},0x{g_ip4:08X})\n"
                ));
            }
        }
        if std::env::var("CELLFORGE_DUMP_DIALOG").is_ok() {
            let pat16: Vec<u8> = "Returning to Pod".encode_utf16().flat_map(|c| c.to_be_bytes()).collect();
            let mut found = 0usize;
            let mut addr = 0x2000_0000u32;
            let mut page = vec![0u8; 0x10000];
            while addr < 0x2F00_0000 && found < 8 {
                if self.mem.read_bytes(addr, &mut page).is_ok() {
                    if let Some(pos) = page.windows(pat16.len()).position(|w| w == pat16.as_slice()) {
                        found += 1;
                        let start = pos.saturating_sub(128) & !1;
                        let end = (pos + 256).min(page.len()) & !1;
                        let mut s16 = String::new();
                        for ch in page[start..end].chunks_exact(2) {
                            let u = u16::from_be_bytes([ch[0], ch[1]]);
                            if (0x20..0x7F).contains(&u) {
                                s16.push(u as u8 as char);
                            } else if u == 0 {
                                s16.push('|');
                            } else {
                                s16.push('.');
                            }
                        }
                        let s8: String = page[start..end]
                            .iter()
                            .map(|&b| if (0x20..0x7F).contains(&b) { b as char } else { '.' })
                            .collect();
                        out.push_str(&format!("[DIALOG-UTF16 @0x{:08X}] {s16}\n[DIALOG-ASCII @0x{:08X}] {s8}\n", addr + pos as u32, addr + pos as u32));
                    }
                }
                addr = addr.wrapping_add(0x10000);
            }
        }
        if !self.kernel.opened_files.is_empty() {
            out.push_str(&format!("Opened files ({}):\n", self.kernel.opened_files.len()));
            for (p, ok) in &self.kernel.opened_files {
                out.push_str(&format!("  [{}] {p}\n", if *ok { "OK" } else { "ERR" }));
            }
        }
        let src_methods = if !self.kernel.rsx.last_frame_methods.is_empty() {
            &self.kernel.rsx.last_frame_methods
        } else {
            &self.kernel.rsx.method_counts
        };
        if !src_methods.is_empty() {
            let mut methods: Vec<_> = src_methods.iter().map(|(&m, &c)| (m, c)).collect();
            methods.sort_by_key(|&(m, _)| m);
            out.push_str(&format!("Last-frame RSX NV4097 methods ({} unique):\n", methods.len()));
            for chunk in methods.chunks(8) {
                out.push_str("  ");
                for (m, c) in chunk {
                    out.push_str(&format!("0x{m:04X}:{c} "));
                }
                out.push('\n');
            }
        }
        if !self.kernel.frame_hle_counts.is_empty() {
            let mut hles: Vec<_> = self
                .kernel
                .frame_hle_counts
                .iter()
                .map(|(k, &v)| (k.as_str(), v))
                .collect();
            hles.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            out.push_str("HLE calls during flips 2500..=2505:\n");
            for (k, v) in hles {
                out.push_str(&format!("  {k}: {v}\n"));
            }
        }
        out
    }

    pub fn start_host_audio(&mut self) {
        if let Err(err) = self.kernel.audio.start_host_output() {
            eprintln!("[CELLFORGE] Audio output unavailable: {err}");
        }
        self.last_audio_mix = std::time::Instant::now();
    }

    pub fn audio_stats(&self) -> (u64, f32, bool) {
        (
            self.kernel.audio.blocks_mixed,
            self.kernel.audio.max_peak,
            self.kernel.audio.has_running_port(),
        )
    }

    pub fn audio_last_peak(&self) -> f32 {
        self.kernel.audio.last_peak
    }

    pub fn audio_qa_stats(&self) -> (u64, u64, u64, u64) {
        (
            self.kernel.audio.active_blocks,
            self.kernel.audio.zero_dropouts,
            self.kernel.audio.boundary_clicks,
            self.kernel.audio.max_zero_run_in_active,
        )
    }

    pub fn audio_wasapi_underruns(&self) -> u64 {
        self.kernel.audio.wasapi_underruns()
    }

    pub fn start_simulated_wasapi_output(&mut self) {
        self.kernel.audio.start_simulated_wasapi_output();
    }

    pub fn save_audio_wav(&self) {
        self.kernel.audio.save_wav_if_requested();
    }

    pub fn last_opened_file(&self) -> Option<(&str, bool)> {
        self.kernel
            .opened_files
            .last()
            .map(|(p, ok)| (p.as_str(), *ok))
    }

    pub fn mix_audio_block(&mut self) -> [f32; cellforge_audio::AUDIO_BLOCK_SAMPLES * 2] {
        let out = self.kernel.audio.mix_block(&self.mem).unwrap_or([0.0; 512]);
        let _ = self.kernel.wake_audio_notify_waiters();
        out
    }

    /// Pumps one due 256-sample (5.333 ms) 48 kHz audio block into the host WASAPI ringbuffer
    /// and returns the woken `cellAudio` notify thread IDs (if a block was mixed).
    fn pump_audio_woken(&mut self) -> Option<Vec<u64>> {
        if !self.kernel.audio.has_running_port() {
            self.last_audio_mix = std::time::Instant::now();
            return None;
        }
        // Exact 256 / 48000 s = 5,333,333 ns (prevents any long-term clock drift vs WASAPI)
        const BLOCK_INTERVAL: std::time::Duration = std::time::Duration::from_nanos(5_333_333);
        const MAX_LAG: std::time::Duration = std::time::Duration::from_millis(64);
        let now = std::time::Instant::now();
        let elapsed = now.saturating_duration_since(self.last_audio_mix);

        let interval = if self.kernel.audio.has_host_output() {
            let queued = self.kernel.audio.queued_stereo_frames();
            let low_water = cellforge_audio::AUDIO_BLOCK_SAMPLES * 14; // ~75 ms safety cushion
            let high_water = cellforge_audio::AUDIO_BLOCK_SAMPLES * 28; // ~149 ms cap
            if queued >= high_water {
                self.last_audio_mix = now;
                return None;
            }
            if queued < low_water {
                // Gentle 11% catch-up (4.8 ms vs 5.333 ms) so queue refills smoothly without outrunning SPU
                std::time::Duration::from_micros(4_800)
            } else {
                BLOCK_INTERVAL
            }
        } else {
            BLOCK_INTERVAL
        };

        if elapsed < interval {
            return None;
        }
        // Never consume an unwritten zero block while MultiStream SPU is still finishing its DMA!
        // Deferring by ~1 ms keeps `read_index` in exact lockstep with SPU (zero dropouts/clicks).
        if elapsed < std::time::Duration::from_millis(18)
            && self.kernel.any_spurs_audio_worker_busy()
            && self.kernel.audio.is_next_block_silent(&self.mem)
        {
            return None;
        }
        // CRITICAL: Always preserve fractional elapsed time (`+= interval`) even during catch-up!
        // Resetting `last_audio_mix = now` threw away 0.67ms/frame (600 vs 625 blocks / 3.33s = 4% starvation).
        if elapsed > MAX_LAG {
            self.last_audio_mix = now - MAX_LAG + interval;
        } else {
            self.last_audio_mix += interval;
        }
        let _ = self.kernel.audio.mix_block(&self.mem);
        Some(self.kernel.wake_audio_notify_waiters())
    }

    pub fn pump_audio(&mut self) -> bool {
        self.pump_audio_woken().is_some()
    }

    /// Immediately schedules ONLY the specified woken audio/SPURS threads (never advancing
    /// `tid=1` or unrelated background worker threads) so every 5.333 ms `cellAudio` tick is
    /// serviced with sub-millisecond latency without stealing frame budget.
    fn service_woken_audio_threads(&mut self, audio_tids: &[u64]) {
        if audio_tids.is_empty() {
            return;
        }
        if self.kernel.current_thread_id().is_some_and(|id| !audio_tids.contains(&id)) {
            self.kernel.threads.yield_current();
            self.slice_used = 0;
        }
        for _ in 0..32 {
            let next_tid = match self.kernel.threads.current {
                Some(id) => Some(id),
                None => self.kernel.threads.ready_queue.front().copied(),
            };
            if !next_tid.is_some_and(|id| audio_tids.contains(&id)) {
                break;
            }
            if self.step_slice(16_384).is_some() {
                break;
            }
        }
    }

    /// Pumps ALL due 48 kHz audio blocks (up to 4 per call to handle slow frame spikes smoothly)
    /// and immediately schedules ONLY the woken audio/SPURS threads (never advancing `tid=1`).
    pub fn service_audio_during_wait(&mut self) {
        for _ in 0..4 {
            let pumped = self.pump_audio_woken();
            let mut tids = pumped.clone().unwrap_or_default();
            for id in self.kernel.wake_spurs_efw_waiters() {
                if !tids.contains(&id) {
                    tids.push(id);
                }
            }
            if !tids.is_empty() {
                self.service_woken_audio_threads(&tids);
            }
            if pumped.is_none() {
                break;
            }
        }
    }

    /// Runs paced background EdgeZlib decompression threads (`0xFFFF_FFFD`) during spare
    /// 60 Hz frame-pace idle time so asset streaming costs 0 ms on active render frames.
    pub fn service_background_io_during_wait(&mut self) {
        let tids = self.kernel.wake_lfq_pace_waiters();
        if !tids.is_empty() {
            self.kernel.in_idle_io_service = true;
            self.service_woken_audio_threads(&tids);
            self.kernel.in_idle_io_service = false;
        }
    }

    pub fn current_ppu_state(&self) -> Option<&PpuThreadState> {
        let tid = self.kernel.current_thread_id()?;
        self.kernel.threads.threads.get(&tid).map(|t| &t.state)
    }

    pub fn tty_output(&self) -> &str {
        self.kernel.tty_output()
    }

    pub fn exit_code(&self) -> Option<i32> {
        self.kernel.exit_code()
    }

    /// Executes a single PPU instruction (or dispatches a syscall). Returns `Some(HaltReason)` if halted.
    pub fn step_one(&mut self) -> Option<HaltReason> {
        if let Some(reason) = &self.halted {
            return Some(reason.clone());
        }
        if (self.steps & 0xFFF) == 0 {
            self.kernel.poll_rsx_fifo(&self.mem);
            self.kernel.tick_timers(self.steps);
        }

        let tid = match self.kernel.schedule_next() {
            ScheduleState::Running(tid) => tid,
            ScheduleState::AllExited => {
                self.halted = Some(HaltReason::AllThreadsExited);
                return self.halted.clone();
            }
            ScheduleState::Deadlock => {
                if self.kernel.wake_earliest_timed_waiter() {
                    match self.kernel.schedule_next() {
                        ScheduleState::Running(tid) => tid,
                        _ => {
                            self.halted = Some(HaltReason::Deadlock);
                            return self.halted.clone();
                        }
                    }
                } else {
                    self.halted = Some(HaltReason::Deadlock);
                    return self.halted.clone();
                }
            }
        };

        let pc_before = self.kernel.threads.threads[&tid].state.pc;
        if self.trace {
            let opcode = u32::try_from(pc_before)
                .ok()
                .and_then(|a| self.mem.read_u32(a).ok())
                .unwrap_or(0);
            let st = &self.kernel.threads.threads[&tid].state;
            eprintln!(
                "[TRACE tid={tid} step={}] PC=0x{pc_before:08X} op=0x{opcode:08X} r3=0x{:X} r11={}",
                self.steps, st.gpr[3], st.gpr[11]
            );
        }

        let outcome = {
            let th = self.kernel.threads.threads.get_mut(&tid).unwrap();
            match self.ppu.step(&mut th.state, &self.mem) {
                Ok(o) => o,
                Err(err) => {
                    self.halted = Some(HaltReason::MemoryFault { pc: pc_before, err });
                    return self.halted.clone();
                }
            }
        };
        self.steps += 1;
        self.slice_used += 1;

        match outcome {
            StepOutcome::Continue => {
                if self.slice_used >= self.slice_limit {
                    self.kernel.threads.yield_current();
                    self.slice_used = 0;
                }
            }
            StepOutcome::Syscall => {
                let sc_num = self.kernel.threads.threads[&tid].state.gpr[11];
                if self.trace {
                    let st = &self.kernel.threads.threads[&tid].state;
                    eprintln!(
                        "[LV2 tid={tid}] syscall {sc_num} (r3=0x{:X}, r4=0x{:X}, r5=0x{:X}, r6=0x{:X})",
                        st.gpr[3], st.gpr[4], st.gpr[5], st.gpr[6]
                    );
                }
                match self.kernel.handle_current_syscall(&self.mem) {
                    SyscallOutcome::Continue => {
                        if self.trace {
                            if let Some(t) = self.kernel.threads.threads.get(&tid) {
                                eprintln!("[LV2 tid={tid}] -> r3=0x{:X}", t.state.gpr[3]);
                            }
                        }
                        if self.kernel.current_thread_id() != Some(tid) {
                            self.slice_used = 0;
                        }
                    }
                    SyscallOutcome::ProcessExit(code) => {
                        self.halted = Some(HaltReason::ProcessExit(code));
                        return self.halted.clone();
                    }
                    SyscallOutcome::Unhandled(number) => {
                        self.halted = Some(HaltReason::UnhandledSyscall {
                            pc: pc_before,
                            number,
                        });
                        return self.halted.clone();
                    }
                }
            }
            StepOutcome::Trap => {
                self.halted = Some(HaltReason::Trap { pc: pc_before });
                return self.halted.clone();
            }
            StepOutcome::Unimplemented(opcode) => {
                self.halted = Some(HaltReason::UnimplementedOpcode {
                    pc: pc_before,
                    opcode,
                });
                return self.halted.clone();
            }
        }
        None
    }

    /// Runs up to `max_steps` PPU instructions on the current thread in a tight loop (fast path when `!trace`).
    pub fn step_slice(&mut self, max_steps: u64) -> Option<HaltReason> {
        if self.trace || max_steps <= 1 {
            return self.step_one();
        }
        if let Some(reason) = &self.halted {
            return Some(reason.clone());
        }
        let prof = self.bench_prof;
        if self.steps == 0 || self.steps.wrapping_sub(self.last_poll_step) >= 16384 {
            self.last_poll_step = self.steps;
            let t_rsx = if prof { Some(std::time::Instant::now()) } else { None };
            self.kernel.poll_rsx_fifo(&self.mem);
            if let Some(t) = t_rsx {
                self.prof_rsx_ns += t.elapsed().as_nanos() as u64;
            }
            self.kernel.tick_timers(self.steps);
        }

        let tid = match self.kernel.schedule_next() {
            ScheduleState::Running(tid) => tid,
            ScheduleState::AllExited => {
                self.halted = Some(HaltReason::AllThreadsExited);
                return self.halted.clone();
            }
            ScheduleState::Deadlock => {
                if self.kernel.wake_earliest_timed_waiter() {
                    match self.kernel.schedule_next() {
                        ScheduleState::Running(tid) => tid,
                        _ => {
                            self.halted = Some(HaltReason::Deadlock);
                            return self.halted.clone();
                        }
                    }
                } else {
                    self.halted = Some(HaltReason::Deadlock);
                    return self.halted.clone();
                }
            }
        };

        let budget = (self.slice_limit - self.slice_used).min(max_steps).max(1);
        let mut ran = 0u64;
        let mut last_pc = 0u64;
        let mut end_outcome = StepOutcome::Continue;
        let mut mem_err: Option<MemoryError> = None;

        let t_ppu = if prof { Some(std::time::Instant::now()) } else { None };
        {
            let state = &mut self.kernel.threads.threads.get_mut(&tid).unwrap().state;
            let ppu = &mut self.ppu;
            let jit = &mut self.jit;
            let recomp = &self.recomp;
            let mem = &self.mem;
            mem.with_batch_read_lock(|| {
                while ran < budget {
                    if let Some(rc) = recomp.as_ref() {
                        let executed = unsafe { rc.run(state, mem, budget - ran) };
                        if executed > 0 {
                            ran += executed;
                            continue;
                        }
                    } else if let Some(jit_engine) = jit.as_mut() {
                        let executed = unsafe { jit_engine.run_block(state, mem, budget - ran) };
                        if executed > 0 {
                            ran += executed;
                            continue;
                        }
                    }
                    last_pc = state.pc;
                    match ppu.step(state, mem) {
                        Ok(StepOutcome::Continue) => {
                            ran += 1;
                        }
                        Ok(other) => {
                            ran += 1;
                            end_outcome = other;
                            break;
                        }
                        Err(err) => {
                            mem_err = Some(err);
                            break;
                        }
                    }
                }
            });
        }
        if let Some(t) = t_ppu {
            self.prof_ppu_ns += t.elapsed().as_nanos() as u64;
        }

        self.steps += ran;
        self.slice_used += ran;
        if prof && std::env::var_os("CELLFORGE_THREAD_PROF").is_some() {
            use std::sync::Mutex;
            static TPROF: std::sync::OnceLock<Mutex<(u64, std::collections::HashMap<u64, (u64, u64)>)>> =
                std::sync::OnceLock::new();
            let m = TPROF.get_or_init(|| Mutex::new((0, std::collections::HashMap::new())));
            if let Ok(mut g) = m.lock() {
                g.0 += ran;
                let e = g.1.entry(tid).or_insert((0, 0));
                e.0 += ran;
                e.1 = last_pc;
                if g.0 >= 500_000_000 {
                    let mut v: Vec<(u64, u64, u64)> = g.1.iter().map(|(&k, &(s, pc))| (k, s, pc)).collect();
                    v.sort_by(|a, b| b.1.cmp(&a.1));
                    let top: Vec<String> = v.iter().take(5).map(|(k, s, pc)| format!("t{k}={:.1}M@0x{pc:08X}", *s as f64 / 1e6)).collect();
                    let mut hle_v: Vec<(&String, &u64)> = self.kernel.frame_hle_counts.iter().collect();
                    hle_v.sort_by(|a, b| b.1.cmp(a.1));
                    let hle_top: Vec<String> = hle_v.iter().take(4).map(|(n, c)| format!("{n}={c}")).collect();
                    eprintln!("[TPROF f={}] {} | HLE: {}", self.kernel.rsx.stats.flip_count, top.join(" "), hle_top.join(" "));
                    self.kernel.frame_hle_counts.clear();
                    g.0 = 0;
                    g.1.clear();
                }
            }
        }

        if let Some(err) = mem_err {
            self.halted = Some(HaltReason::MemoryFault { pc: last_pc, err });
            return self.halted.clone();
        }

        match end_outcome {
            StepOutcome::Continue => {
                if self.slice_used >= self.slice_limit {
                    self.kernel.threads.yield_current();
                    self.slice_used = 0;
                }
            }
            StepOutcome::Syscall => {
                let t_sys = if prof { Some(std::time::Instant::now()) } else { None };
                let sys_r11 = if prof {
                    self.kernel.threads.threads.get(&tid).map(|t| t.state.gpr[11]).unwrap_or(0)
                } else {
                    0
                };
                let sys_out = self.kernel.handle_current_syscall(&self.mem);
                if let Some(t) = t_sys {
                    let ns = t.elapsed().as_nanos() as u64;
                    self.prof_sys_ns += ns;
                    if ns >= 2_500_000 && std::env::var_os("CELLFORGE_TRACE_SPIKES").is_some() {
                        eprintln!(
                            "[SLOW-SYS f={}] tid={tid} pc=0x{last_pc:08X} r11={sys_r11} dt={:.2}ms",
                            self.kernel.rsx.stats.flip_count,
                            (ns as f64) / 1e6
                        );
                    }
                }
                match sys_out {
                    SyscallOutcome::Continue => {
                        if self.kernel.current_thread_id() != Some(tid) {
                            self.slice_used = 0;
                        }
                    }
                    SyscallOutcome::ProcessExit(code) => {
                        self.halted = Some(HaltReason::ProcessExit(code));
                        return self.halted.clone();
                    }
                    SyscallOutcome::Unhandled(number) => {
                        self.halted = Some(HaltReason::UnhandledSyscall {
                            pc: last_pc,
                            number,
                        });
                        return self.halted.clone();
                    }
                }
            }
            StepOutcome::Trap => {
                self.halted = Some(HaltReason::Trap { pc: last_pc });
                return self.halted.clone();
            }
            StepOutcome::Unimplemented(opcode) => {
                self.halted = Some(HaltReason::UnimplementedOpcode {
                    pc: last_pc,
                    opcode,
                });
                return self.halted.clone();
            }
        }
        None
    }

    /// Runs up to `step_budget` PPU instructions (or 60 ms wall-clock safety cap),
    /// stopping early as soon as a new RSX frame flips.
    pub fn step_until_flip_or_budget(&mut self, step_budget: u64) -> Option<PresentedFrame> {
        let start_flips = self.kernel.rsx.stats.flip_count;
        let target_steps = self.steps.saturating_add(step_budget);
        let t_start = std::time::Instant::now();
        let mut last_audio_check_step = self.steps;
        let mut slices = 0u32;
        while self.steps < target_steps {
            if self.steps.wrapping_sub(last_audio_check_step) >= 65_536 {
                last_audio_check_step = self.steps;
                self.service_audio_during_wait();
            }
            let rem = target_steps - self.steps;
            if self.step_slice(rem).is_some() {
                break;
            }
            if self.kernel.rsx.stats.flip_count > start_flips {
                self.service_audio_during_wait();
                return self.kernel.rsx.take_latest_frame();
            }
            slices += 1;
            if (slices & 63) == 0 && t_start.elapsed() >= std::time::Duration::from_millis(60) {
                break;
            }
        }
        self.service_audio_during_wait();
        self.kernel.rsx.take_latest_frame()
    }
}

pub fn discover_dev_flash() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("CELLFORGE_DEV_FLASH") {
        let p = PathBuf::from(env_dir);
        if p.join("sys").join("external").exists() {
            return Some(p);
        }
    }
    let mut candidates = vec![PathBuf::from("dev_flash")];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("dev_flash"));
        }
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let dl = PathBuf::from(&profile).join("Downloads");
        if let Ok(rd) = std::fs::read_dir(&dl) {
            for ent in rd.flatten() {
                let p = ent.path().join("dev_flash");
                if p.join("sys").join("external").exists() {
                    candidates.push(p);
                }
            }
        }
        candidates.push(PathBuf::from(&profile).join("AppData").join("Roaming").join("rpcs3").join("dev_flash"));
    }
    candidates
        .into_iter()
        .find(|p| p.join("sys").join("external").exists())
}

pub fn run_elf_bytes(elf_bytes: &[u8], cfg: &RunConfig) -> Result<RunResult, LoaderError> {
    let mut session = EmulatorSession::new(elf_bytes, cfg)?;
    let halt_reason = loop {
        if session.steps >= cfg.max_steps {
            break HaltReason::MaxStepsReached;
        }
        if let Some(reason) = session.step_one() {
            break reason;
        }
    };
    Ok(RunResult {
        exit_code: session.exit_code(),
        steps: session.steps,
        tty_output: session.tty_output().to_owned(),
        halt_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_input::buttons;
    use cellforge_loader::test_elf::{
        self, encode_addi, encode_bctrl, encode_ld, encode_li32, encode_lwz, encode_mtctr,
        encode_std, encode_stw,
    };
    use cellforge_lv2::{HleRegistry, HLE_STUB_PAGE};
    use cellforge_memory::MemoryBus;

    #[test]
    fn test_runs_hello_world_elf_end_to_end() {
        let elf = test_elf::build_hello_world_elf();
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                max_steps: 10_000,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(0));
        assert_eq!(res.exit_code, Some(0));
        assert_eq!(res.tty_output, "Hello from PS3 PPU!\n");
    }

    #[test]
    fn test_max_steps_guard_stops_infinite_loop() {
        let elf = test_elf::build_ppc64_elf(0x0001_0000, &[0x4800_0000], &[]);
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                max_steps: 50,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::MaxStepsReached);
        assert_eq!(res.steps, 50);
    }

    #[test]
    fn test_fpu_and_vmx_vector_elf_end_to_end() {
        let mut code = Vec::new();
        code.push((4u32 << 26) | (1 << 21) | (2 << 16) | 908);
        code.push((4u32 << 26) | (2 << 21) | (3 << 16) | 908);
        code.push((4u32 << 26) | (3 << 21) | (1 << 16) | (2 << 11) | 128);
        code.push((31u32 << 26) | (3 << 21) | (0 << 16) | (1 << 11) | (231 << 1));
        code.push(encode_lwz(3, 1, 0));
        code.push(encode_addi(11, 0, 3));
        code.push(0x4400_0002);

        let elf = test_elf::build_ppc64_elf(0x0001_0000, &code, &[]);
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(5));
        assert_eq!(res.exit_code, Some(5));
    }

    #[test]
    fn test_multithreaded_mutex_condvar_elf_end_to_end() {
        let load_vaddr: u32 = 0x0001_0000;
        let code_start = load_vaddr + 16;

        let mut main_code: Vec<u32> = Vec::new();
        main_code.push(encode_addi(11, 0, 100));
        main_code.push(encode_addi(3, 1, 0));
        main_code.push(encode_addi(4, 0, 0));
        main_code.push(0x4400_0002);
        main_code.push(encode_addi(11, 0, 102));
        main_code.push(encode_lwz(3, 1, 0));
        main_code.push(0x4400_0002);
        let patch_worker_pc_idx = main_code.len();
        main_code.push(0);
        main_code.push(0);
        main_code.push(encode_std(10, 1, 16));
        main_code.push(encode_addi(10, 0, 0));
        main_code.push(encode_std(10, 1, 24));
        main_code.push(encode_addi(11, 0, 52));
        main_code.push(encode_addi(3, 1, 8));
        main_code.push(encode_addi(4, 1, 16));
        main_code.push(encode_lwz(5, 1, 0));
        main_code.push(encode_addi(6, 0, 1000));
        main_code.extend_from_slice(&encode_li32(7, 0x10000));
        main_code.push(encode_addi(8, 0, 1));
        main_code.push(0x4400_0002);
        main_code.push(encode_addi(11, 0, 43));
        main_code.push(0x4400_0002);
        let patch_m_idx = main_code.len();
        main_code.push(0);
        main_code.push(0);
        main_code.push(encode_addi(11, 0, 403));
        main_code.push(encode_addi(3, 0, 1));
        main_code.push(encode_addi(5, 0, 1));
        main_code.push(encode_addi(6, 0, 0));
        main_code.push(0x4400_0002);
        main_code.push(encode_addi(11, 0, 104));
        main_code.push(encode_lwz(3, 1, 0));
        main_code.push(0x4400_0002);
        main_code.push(encode_addi(11, 0, 44));
        main_code.push(encode_ld(3, 1, 8));
        main_code.push(encode_addi(4, 1, 32));
        main_code.push(0x4400_0002);
        main_code.push(encode_addi(11, 0, 3));
        main_code.push(encode_ld(3, 1, 32));
        main_code.push(0x4400_0002);

        let worker_pc = code_start + (main_code.len() as u32) * 4;
        let [w_hi, w_lo] = encode_li32(10, worker_pc);
        main_code[patch_worker_pc_idx] = w_hi;
        main_code[patch_worker_pc_idx + 1] = w_lo;

        let mut worker_code: Vec<u32> = Vec::new();
        worker_code.push(encode_stw(3, 1, 0));
        worker_code.push(encode_addi(11, 0, 102));
        worker_code.push(encode_lwz(3, 1, 0));
        worker_code.push(0x4400_0002);
        let patch_w_idx = main_code.len() + worker_code.len();
        worker_code.push(0);
        worker_code.push(0);
        worker_code.push(encode_addi(11, 0, 403));
        worker_code.push(encode_addi(3, 0, 1));
        worker_code.push(encode_addi(5, 0, 1));
        worker_code.push(encode_addi(6, 0, 0));
        worker_code.push(0x4400_0002);
        worker_code.push(encode_addi(11, 0, 104));
        worker_code.push(encode_lwz(3, 1, 0));
        worker_code.push(0x4400_0002);
        worker_code.push(encode_addi(11, 0, 41));
        worker_code.push(encode_addi(3, 0, 42));
        worker_code.push(0x4400_0002);

        let mut all_code = main_code;
        all_code.extend_from_slice(&worker_code);

        let rodata_addr = code_start + (all_code.len() as u32) * 4;
        let [m_hi, m_lo] = encode_li32(4, rodata_addr);
        all_code[patch_m_idx] = m_hi;
        all_code[patch_m_idx + 1] = m_lo;
        let [wmsg_hi, wmsg_lo] = encode_li32(4, rodata_addr + 1);
        all_code[patch_w_idx] = wmsg_hi;
        all_code[patch_w_idx + 1] = wmsg_lo;

        let elf = test_elf::build_ppc64_elf(load_vaddr, &all_code, b"MW");
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(42));
        assert_eq!(res.tty_output, "MW");
    }

    #[test]
    fn test_deadlock_detected_cleanly() {
        let code = [
            encode_addi(11, 0, 100),
            encode_addi(3, 1, 0),
            encode_addi(4, 0, 0),
            0x4400_0002,
            encode_addi(11, 0, 102),
            encode_lwz(3, 1, 0),
            0x4400_0002,
            encode_addi(11, 0, 102),
            encode_lwz(3, 1, 0),
            0x4400_0002,
        ];
        let elf = test_elf::build_ppc64_elf(0x0001_0000, &code, &[]);
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::Deadlock);
    }

    #[test]
    fn test_vfs_and_hle_stub_call_elf_end_to_end() {
        let root = std::env::temp_dir().join("cellforge_app_vfs_hle_test");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let tmp_mem = MemoryBus::new().unwrap();
        let mut reg = HleRegistry::new();
        reg.install_default_stubs(&tmp_mem).unwrap();
        let check_cb_addr = reg.lookup_stub_addr("cellSysutil", 0x189A_74DA).unwrap();
        assert_eq!(check_cb_addr, HLE_STUB_PAGE);

        let load_vaddr: u32 = 0x0001_0000;
        let code_start = load_vaddr + 16;
        let mut code: Vec<u32> = Vec::new();
        code.extend_from_slice(&encode_li32(12, check_cb_addr));
        code.push(encode_mtctr(12));
        code.push(encode_bctrl());
        let patch_path_idx = code.len();
        code.push(0);
        code.push(0);
        code.push(encode_addi(11, 0, 801));
        code.push(encode_addi(4, 0, 0x0242));
        code.push(encode_addi(5, 1, 0));
        code.push(0x4400_0002);
        let patch_data_idx = code.len();
        code.push(0);
        code.push(0);
        code.push(encode_addi(11, 0, 803));
        code.push(encode_lwz(3, 1, 0));
        code.push(encode_addi(5, 0, 2));
        code.push(encode_addi(6, 0, 0));
        code.push(0x4400_0002);
        code.push(encode_addi(11, 0, 804));
        code.push(encode_lwz(3, 1, 0));
        code.push(0x4400_0002);
        code.push(encode_addi(11, 0, 3));
        code.push(encode_addi(3, 0, 0));
        code.push(0x4400_0002);

        let rodata_addr = code_start + (code.len() as u32) * 4;
        let path_bytes = b"/dev_hdd0/hi.txt\0";
        let data_bytes = b"OK";
        let [p_hi, p_lo] = encode_li32(3, rodata_addr);
        code[patch_path_idx] = p_hi;
        code[patch_path_idx + 1] = p_lo;
        let [d_hi, d_lo] = encode_li32(4, rodata_addr + path_bytes.len() as u32);
        code[patch_data_idx] = d_hi;
        code[patch_data_idx + 1] = d_lo;

        let mut rodata = Vec::new();
        rodata.extend_from_slice(path_bytes);
        rodata.extend_from_slice(data_bytes);

        let elf = test_elf::build_ppc64_elf(load_vaddr, &code, &rodata);
        let res = run_elf_bytes(
            &elf,
            &RunConfig {
                mounts: vec![("/dev_hdd0".to_owned(), root.clone())],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(0));
        assert_eq!(std::fs::read_to_string(root.join("hi.txt")).unwrap(), "OK");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_demo_2d_elf_renders_frame_and_responds_to_pad() {
        let elf = test_elf::build_demo_2d_elf();
        let mut session = EmulatorSession::new(&elf, &RunConfig::default()).unwrap();

        // Frame 1: background fill (57600 * 5 insns ~= 290k) + first sprite draw (~12k)
        let frame1 = session
            .step_until_flip_or_budget(500_000)
            .expect("first 2D frame must flip");
        assert_eq!(frame1.width, 320);
        assert_eq!(frame1.height, 180);
        assert_eq!(frame1.flip_count, 1);

        // Pixel at (144, 74) should be cyan sprite (0x00, 0xE5, 0xFF, 0xFF)
        let px_at = |f: &PresentedFrame, x: usize, y: usize| -> [u8; 4] {
            let off = (y * (f.width as usize) + x) * 4;
            [f.rgba[off], f.rgba[off + 1], f.rgba[off + 2], f.rgba[off + 3]]
        };
        assert_eq!(px_at(&frame1, 0, 0), [0x10, 0x18, 0x28, 0xFF]); // dark navy bg
        assert_eq!(px_at(&frame1, 144, 74), [0x00, 0xE5, 0xFF, 0xFF]); // cyan sprite

        // Press DPAD_RIGHT -> sprite moves from x=144 to x=148!
        session
            .input()
            .set_button(0, false, buttons::CELL_PAD_CTRL_RIGHT, true);
        let frame2 = session
            .step_until_flip_or_budget(100_000)
            .expect("second 2D frame must flip");
        assert_eq!(frame2.flip_count, 2);
        // Old left edge (144, 74) is now erased back to background, and new right edge (176, 74) is cyan!
        assert_eq!(px_at(&frame2, 144, 74), [0x10, 0x18, 0x28, 0xFF]);
        assert_eq!(px_at(&frame2, 176, 74), [0x00, 0xE5, 0xFF, 0xFF]);
    }

    #[test]
    fn test_spu_offload_dma_and_ppu_sync_end_to_end() {
        use cellforge_loader::test_elf::encode_li_u32;
        use cellforge_spu::{asm, mfc};

        // SPU program: DMA GET 16 bytes from 0x2000_0000 -> LS 0x1000, add 100 to each word, DMA PUT -> 0x2000_0010, stop
        let spu_prog = [
            asm::ila(0x1000, 10),
            asm::rr(0x10D, 0, mfc::CH_MFC_LSA, 10),
            asm::ri16(0x082, 0x2000, 11),
            asm::rr(0x10D, 0, mfc::CH_MFC_EAL, 11),
            asm::ri16(0x081, 16, 12),
            asm::rr(0x10D, 0, mfc::CH_MFC_SIZE, 12),
            asm::ri16(0x081, mfc::MFC_GET_CMD, 13),
            asm::rr(0x10D, 0, mfc::CH_MFC_CMD, 13),
            asm::ri16(0x061, 0x1000 >> 2, 1),                // lqa r1, 0x1000
            (0x1C << 24) | (100 << 14) | (1 << 7) | 2,       // ai r2, r1, 100
            asm::ri16(0x041, 0x1010 >> 2, 2),                // stqa r2, 0x1010
            asm::ila(0x1010, 10),
            asm::rr(0x10D, 0, mfc::CH_MFC_LSA, 10),
            asm::ri16(0x082, 0x2000, 11),
            asm::ri16(0x0C1, 0x0010, 11),
            asm::rr(0x10D, 0, mfc::CH_MFC_EAL, 11),
            asm::ri16(0x081, 16, 12),
            asm::rr(0x10D, 0, mfc::CH_MFC_SIZE, 12),
            asm::ri16(0x081, mfc::MFC_PUT_CMD, 13),
            asm::rr(0x10D, 0, mfc::CH_MFC_CMD, 13),
            asm::stop(0),
        ];
        let mut spu_bytes = Vec::with_capacity(spu_prog.len() * 4);
        for w in spu_prog {
            spu_bytes.extend_from_slice(&w.to_be_bytes());
        }

        let load_vaddr: u32 = 0x0001_0000;
        let code_start = load_vaddr + 16;
        let mut c: Vec<u32> = Vec::new();
        // 1. Allocate 64KB at 0x2000_0000 via sys_memory_allocate(0x10000, 0x200, &0(r1))
        c.push(encode_addi(11, 0, 348));
        c.extend_from_slice(&encode_li_u32(3, 0x10000));
        c.push(encode_addi(4, 0, 0x200));
        c.push(encode_addi(5, 1, 0));
        c.push(0x4400_0002);
        // 2. Write 42 to 0x2000_0000
        c.push(encode_lwz(20, 1, 0)); // r20 = 0x2000_0000
        c.push(encode_addi(21, 0, 42));
        c.push(encode_stw(21, 20, 0));
        // 3. sys_spu_thread_initialize(&4(r1), spu_img_addr, spu_bytes.len(), 0)
        let patch_spu_img = c.len();
        c.push(0);
        c.push(0);
        c.push(encode_addi(11, 0, 172));
        c.push(encode_addi(3, 1, 4));
        c.push(encode_addi(5, 0, spu_bytes.len() as i16));
        c.push(encode_addi(6, 0, 0));
        c.push(0x4400_0002);
        // 4. sys_spu_thread_group_start(spu_id, 1000)
        c.push(encode_addi(11, 0, 173));
        c.push(encode_lwz(3, 1, 4));
        c.push(encode_addi(4, 0, 1000));
        c.push(0x4400_0002);
        // 5. Read result from 0x2000_0010 (should be 42 + 100 = 142!) and exit(result)
        c.push(encode_lwz(3, 20, 16));
        c.push(encode_addi(11, 0, 3));
        c.push(0x4400_0002);

        let spu_img_addr = code_start + (c.len() as u32) * 4;
        let [s_hi, s_lo] = encode_li32(4, spu_img_addr);
        c[patch_spu_img] = s_hi;
        c[patch_spu_img + 1] = s_lo;

        let elf = test_elf::build_ppc64_elf(load_vaddr, &c, &spu_bytes);
        let res = run_elf_bytes(&elf, &RunConfig::default()).unwrap();
        assert_eq!(res.halt_reason, HaltReason::ProcessExit(142));
        assert_eq!(res.exit_code, Some(142));
    }

    #[test]
    fn test_cell_audio_hle_and_mix_block_end_to_end() {
        use cellforge_loader::test_elf::encode_li_u32;

        // Discover HLE stub addresses for cellAudio
        let tmp_mem = MemoryBus::new().unwrap();
        let mut reg = HleRegistry::new();
        reg.install_default_stubs(&tmp_mem).unwrap();
        let a_init = reg.lookup_stub_addr("cellAudio", 0x0B16_8F92).unwrap();
        let a_open = reg.lookup_stub_addr("cellAudio", 0xCD7B_C431).unwrap();
        let a_start = reg.lookup_stub_addr("cellAudio", 0x89BE_28F2).unwrap();
        let a_cfg = reg.lookup_stub_addr("cellAudio", 0x74A6_6AF0).unwrap();

        let mut c: Vec<u32> = Vec::new();
        let call = |code: &mut Vec<u32>, addr: u32| {
            code.extend_from_slice(&encode_li_u32(12, addr));
            code.push(encode_mtctr(12));
            code.push(encode_bctrl());
        };

        // 1. cellAudioInit()
        call(&mut c, a_init);
        // 2. Write CellAudioPortParam at 0(r1): nChannel=2 (u64@0), nBlock=8 (u64@8), attr=0 (u64@16), level=1.0f32 (u32@24)
        c.push(encode_addi(10, 0, 2));
        c.push(encode_std(10, 1, 0));
        c.push(encode_addi(10, 0, 8));
        c.push(encode_std(10, 1, 8));
        c.push(encode_addi(10, 0, 0));
        c.push(encode_std(10, 1, 16));
        c.extend_from_slice(&encode_li_u32(10, 1.0f32.to_bits()));
        c.push(encode_stw(10, 1, 24));
        // 3. cellAudioPortOpen(&0(r1), &32(r1))
        c.push(encode_addi(3, 1, 0));
        c.push(encode_addi(4, 1, 32));
        call(&mut c, a_open);
        // 4. cellAudioPortStart(port)
        c.push(encode_lwz(3, 1, 32));
        call(&mut c, a_start);
        // 5. cellAudioGetPortConfig(port, &48(r1)) -> portAddr is u32 at 48+28 = 76(r1)
        c.push(encode_lwz(3, 1, 32));
        c.push(encode_addi(4, 1, 48));
        call(&mut c, a_cfg);
        // 6. Write 0.75f32 into portAddr[0] (left channel sample 0)
        c.push(encode_lwz(20, 1, 76));
        c.extend_from_slice(&encode_li_u32(21, 0.75f32.to_bits()));
        c.push(encode_stw(21, 20, 0));
        // 7. Exit(0)
        c.push(encode_addi(11, 0, 3));
        c.push(encode_addi(3, 0, 0));
        c.push(0x4400_0002);

        let elf = test_elf::build_ppc64_elf(0x0001_0000, &c, &[]);
        let mut session = EmulatorSession::new(&elf, &RunConfig::default()).unwrap();
        while session.step_one().is_none() {}
        assert_eq!(session.halted, Some(HaltReason::ProcessExit(0)));

        let mixed = session.mix_audio_block();
        assert!((mixed[0] - 0.75).abs() < 1e-5, "got {}", mixed[0]);
    }
}
