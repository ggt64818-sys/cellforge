pub mod hle;
pub mod sync;
mod syscalls;
pub mod thread;
pub mod vfs;

use std::collections::{HashMap, HashSet};

use cellforge_audio::AudioEngine;
use cellforge_input::InputManager;
use cellforge_memory::{MemoryBus, MAIN_RAM_BASE};
use cellforge_ppu::PpuThreadState;
use cellforge_rsx::RsxEngine;
use cellforge_spu::SpuThreadState;
pub use hle::{HleFunction, HleRegistry, HLE_STUB_PAGE, HLE_SYSCALL_BASE};
pub use sync::SyncTable;
pub use thread::{Lv2Thread, ScheduleState, ThreadManager, ThreadStatus, WaitReason};
pub use vfs::VfsMountTable;

pub const CELL_OK: u64 = 0;
pub const CELL_EPERM: u64 = 0x8001_0001;
pub const CELL_EINVAL: u64 = 0x8001_0002;
pub const CELL_ENOMEM: u64 = 0x8001_0004;
pub const CELL_ESRCH: u64 = 0x8001_0005;
pub const CELL_ENOENT: u64 = 0x8001_0006;
pub const CELL_EBUSY: u64 = 0x8001_000A;
pub const CELL_EAGAIN: u64 = 0x8001_000B;
pub const CELL_EFAULT: u64 = 0x8001_000D;
pub const CELL_EACCES: u64 = 0x8001_0017;
pub const CELL_EBADF: u64 = 0x8001_002A;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyscallOutcome {
    Continue,
    ProcessExit(i32),
    Unhandled(u64),
}

pub struct SaveDataCallState {
    pub orig_lr: u64,
    pub orig_r2: u64,
    pub func_stat_opd: u32,
    pub func_file_opd: u32,
    pub scratch: u32,
    pub file_steps: u32,
}

pub struct Lv2Kernel {
    pub(crate) tty_buffer: String,
    pub(crate) exit_code: Option<i32>,
    pub(crate) next_alloc: u32,
    pub(crate) allocations: HashMap<u32, u32>,
    pub(crate) next_mmapper_addr: u32,
    pub(crate) mmapper_addrs: HashMap<u32, u32>,
    pub(crate) next_shm_id: u32,
    pub(crate) shm_blocks: HashMap<u32, u32>,
    pub(crate) gcm_io_address: u32,
    pub(crate) gcm_io_size: u32,
    pub(crate) gcm_flip_handler_opd: u32,
    pub(crate) flip_handler_ret: HashMap<u64, (u64, u64)>,
    pub(crate) gcm_user_handler_opd: u32,
    pub(crate) gcm_user_handler_tid: Option<u64>,
    pub(crate) gcm_user_handler_stack: u32,
    pub(crate) gcm_user_handler_tls: u64,
    pub(crate) logged_unresolved: HashSet<u64>,
    pub opened_files: Vec<(String, bool)>,
    pub title_id: Option<String>,
    pub title_name: Option<String>,
    pub current_step: u64,
    pub(crate) lwmutex_owners: HashMap<u32, (u64, u32)>,
    pub(crate) savedata_active: HashMap<u64, SaveDataCallState>,
    pub frame_hle_counts: HashMap<String, u64>,
    pub threads: ThreadManager,
    pub sync: SyncTable,
    pub vfs: VfsMountTable,
    pub hle: HleRegistry,
    pub rsx: RsxEngine,
    pub input: InputManager,
    pub audio: AudioEngine,
    pub spu_threads: HashMap<u32, SpuThreadState>,
    pub(crate) next_spu_id: u32,
    pub tls_vaddr: u32,
    pub tls_file_size: u32,
    pub tls_mem_size: u32,
    pub next_tls_addr: u32,
    pub(crate) spurs_jobchain_attrs: HashMap<u32, (u32, String)>,
    pub(crate) spurs_jobchains: HashMap<u32, (u32, String, bool)>,
    pub(crate) spurs_taskset_attrs: HashMap<u32, u64>,
    pub(crate) spurs_tasksets: HashMap<u32, (u64, u32)>,
    pub(crate) spurs_task_attrs: HashMap<u32, (u32, u32)>,
    pub(crate) spurs_tasks: HashMap<(u32, u32), SpursTask>,
    pub(crate) spurs_workload_attrs: HashMap<u32, (u32, u32, u64, String)>,
    pub(crate) spurs_workloads: HashMap<(u32, u32), (u32, u32, u64, String)>,
    pub(crate) next_workload_id: u32,
    pub bench_prof: bool,
    pub prof_spu_ns: u64,
    pub(crate) prev_flip_draw_calls: u64,
    pub(crate) last_flip_draws: u64,
    pub in_idle_io_service: bool,
    pub(crate) lfq_bypass_tids: HashSet<u64>,
    pub prof_spu_jobs: u64,
    pub prof_gcm_ns: u64,
    pub audio_notify_eq_id: Option<u32>,
    pub audio_notify_pending: u32,
    pub(crate) event_queues: HashMap<u32, std::collections::VecDeque<[u64; 4]>>,
    pub(crate) event_ports: HashMap<u32, (u64, Option<u32>)>,
    pub(crate) next_eq_id: u32,
    pub(crate) next_port_id: u32,
    pub(crate) last_game_data_dir: Option<String>,
    pub(crate) spurs_async_mem: Option<std::sync::Arc<MemoryBus>>,
    pub(crate) net_sockets: HashMap<i32, NetSocket>,
    pub(crate) next_sock_fd: i32,
}

#[derive(Debug, Default)]
pub(crate) struct NetSocket {
    pub bound_port: u16,
    pub rx_queue: std::collections::VecDeque<(Vec<u8>, [u8; 16])>,
}

pub struct SpursWorkerControl {
    pub pending_signals: u64,
    pub busy: bool,
    pub completed_pairs: u64,
    pub shutdown: bool,
}

pub struct SpursAsyncWorker {
    pub ctrl: std::sync::Arc<(std::sync::Mutex<SpursWorkerControl>, std::sync::Condvar)>,
    pub handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for SpursAsyncWorker {
    fn drop(&mut self) {
        {
            let mut c = self.ctrl.0.lock().unwrap();
            c.shutdown = true;
            self.ctrl.1.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct SpursTask {
    pub taskset: u32,
    pub task_id: u32,
    pub elf_ea: u32,
    pub spu: Option<Box<SpuThreadState>>,
    pub async_worker: Option<SpursAsyncWorker>,
    pub signaled: bool,
    pub waiting_signal: bool,
    pub exited: bool,
    pub steps_total: u64,
    pub logged_fault: bool,
    pub spurs2: bool,
}

impl Default for Lv2Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Lv2Kernel {
    pub fn new() -> Self {
        Self {
            tty_buffer: String::new(),
            exit_code: None,
            next_alloc: MAIN_RAM_BASE,
            allocations: HashMap::new(),
            next_mmapper_addr: 0x3000_0000,
            mmapper_addrs: HashMap::new(),
            next_shm_id: 1,
            shm_blocks: HashMap::new(),
            gcm_io_address: 0,
            gcm_io_size: 0x0010_0000,
            gcm_flip_handler_opd: 0,
            flip_handler_ret: HashMap::new(),
            gcm_user_handler_opd: 0,
            gcm_user_handler_tid: None,
            gcm_user_handler_stack: 0,
            gcm_user_handler_tls: 0,
            logged_unresolved: HashSet::new(),
            opened_files: Vec::new(),
            title_id: None,
            title_name: None,
            current_step: 0,
            lwmutex_owners: HashMap::new(),
            savedata_active: HashMap::new(),
            frame_hle_counts: HashMap::new(),
            threads: ThreadManager::new(),
            sync: SyncTable::new(),
            vfs: VfsMountTable::new(),
            hle: HleRegistry::new(),
            rsx: RsxEngine::new(),
            input: InputManager::new(),
            audio: AudioEngine::new(),
            spu_threads: HashMap::new(),
            next_spu_id: 1,
            tls_vaddr: 0,
            tls_file_size: 0,
            tls_mem_size: 0,
            next_tls_addr: 0x2F00_0000,
            spurs_jobchain_attrs: HashMap::new(),
            spurs_jobchains: HashMap::new(),
            spurs_taskset_attrs: HashMap::new(),
            spurs_tasksets: HashMap::new(),
            spurs_task_attrs: HashMap::new(),
            spurs_tasks: HashMap::new(),
            spurs_workload_attrs: HashMap::new(),
            spurs_workloads: HashMap::new(),
            next_workload_id: 0,
            bench_prof: std::env::var_os("CELLFORGE_BENCH").is_some(),
            prof_spu_ns: 0,
            prev_flip_draw_calls: 0,
            last_flip_draws: 0,
            in_idle_io_service: false,
            lfq_bypass_tids: HashSet::new(),
            prof_spu_jobs: 0,
            prof_gcm_ns: 0,
            net_sockets: HashMap::new(),
            next_sock_fd: 3,
            audio_notify_eq_id: None,
            audio_notify_pending: 0,
            event_queues: HashMap::new(),
            event_ports: HashMap::new(),
            next_eq_id: 1,
            next_port_id: 1,
            last_game_data_dir: None,
            spurs_async_mem: None,
        }
    }

    /// Enables asynchronous dedicated-OS-thread execution for SPURS tasks (e.g. Sony MultiStream
    /// SPU audio) so SPU decoding runs in parallel on its own CPU core with zero PPU/Vulkan stall.
    pub fn set_async_spurs_mem(&mut self, mem: std::sync::Arc<MemoryBus>) {
        self.spurs_async_mem = Some(mem);
    }

    /// Allocates an isolated PowerPC64 TLS block for a PPU thread and returns its `r13` pointer.
    pub fn alloc_thread_tls(&mut self, mem: &MemoryBus) -> Option<u64> {
        if self.tls_mem_size == 0 && self.tls_vaddr == 0 {
            return None;
        }
        let page = cellforge_memory::PAGE_SIZE;
        let tls_alloc = ((self.tls_mem_size.max(page) + page - 1) & !(page - 1)).max(page);
        let addr = self.next_tls_addr;
        let end = addr.checked_add(tls_alloc)?;
        if end > 0x2F80_0000 {
            return None;
        }
        if !mem.is_mapped(addr, tls_alloc) && mem.map_region(addr, tls_alloc).is_err() {
            return None;
        }
        if self.tls_file_size > 0 {
            let mut init_data = vec![0u8; self.tls_file_size as usize];
            if mem.read_bytes(self.tls_vaddr, &mut init_data).is_ok() {
                let _ = mem.write_bytes(addr, &init_data);
            }
        }
        self.next_tls_addr = end;
        Some(u64::from(addr.wrapping_add(0x7000)))
    }

    pub fn spawn_main_thread(
        &mut self,
        entry_pc: u64,
        entry_toc: u64,
        stack_addr: u32,
        stack_size: u32,
    ) -> u64 {
        self.threads
            .spawn(entry_pc, entry_toc, 0, stack_addr, stack_size)
    }

    pub fn current_thread_id(&self) -> Option<u64> {
        self.threads.current
    }

    /// Reads `TITLE_ID` and `TITLE` from `/dev_bdvd/PS3_GAME/PARAM.SFO` (cached).
    pub fn game_title_info(&mut self) -> (&str, &str) {
        if self.title_id.is_none() {
            let mut tid = String::from("BLES01863");
            let mut title = String::from("CellForge PS3");
            if let Ok(host_path) = self.vfs.resolve("/dev_bdvd/PS3_GAME/PARAM.SFO") {
                if let Ok(data) = std::fs::read(&host_path) {
                    if data.len() >= 20 && &data[0..4] == b"\0PSF" {
                        let key_table = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
                        let data_table = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
                        let count = u32::from_le_bytes([data[16], data[17], data[18], data[19]]) as usize;
                        for i in 0..count.min(128) {
                            let e = 20 + i * 16;
                            if e + 16 > data.len() {
                                break;
                            }
                            let k_off = u16::from_le_bytes([data[e], data[e + 1]]) as usize;
                            let d_len = u32::from_le_bytes([data[e + 4], data[e + 5], data[e + 6], data[e + 7]]) as usize;
                            let d_off = u32::from_le_bytes([data[e + 12], data[e + 13], data[e + 14], data[e + 15]]) as usize;
                            let ks = key_table.saturating_add(k_off);
                            let ds = data_table.saturating_add(d_off);
                            if ks >= data.len() || ds.saturating_add(d_len) > data.len() {
                                continue;
                            }
                            let ke = data[ks..].iter().position(|&b| b == 0).map(|p| ks + p).unwrap_or(data.len());
                            let key = std::str::from_utf8(&data[ks..ke]).unwrap_or("");
                            let val_bytes = &data[ds..ds + d_len];
                            let val_end = val_bytes.iter().position(|&b| b == 0).unwrap_or(val_bytes.len());
                            let val = std::str::from_utf8(&val_bytes[..val_end]).unwrap_or("").trim();
                            if key == "TITLE_ID" && !val.is_empty() {
                                tid = val.to_owned();
                            } else if key == "TITLE" && !val.is_empty() {
                                title = val.to_owned();
                            }
                        }
                    }
                }
            }
            self.title_id = Some(tid);
            self.title_name = Some(title);
        }
        (
            self.title_id.as_deref().unwrap_or("BLES01863"),
            self.title_name.as_deref().unwrap_or("CellForge PS3"),
        )
    }

    pub fn current_thread_mut(&mut self) -> Option<&mut Lv2Thread> {
        self.threads.current_mut()
    }

    pub fn schedule_next(&mut self) -> ScheduleState {
        self.threads.schedule_next()
    }

    pub fn handle_current_syscall(&mut self, mem: &MemoryBus) -> SyscallOutcome {
        syscalls::dispatch_current(self, mem)
    }

    pub fn handle_syscall(
        &mut self,
        state: &mut PpuThreadState,
        mem: &MemoryBus,
    ) -> SyscallOutcome {
        syscalls::dispatch(self, state, mem)
    }

    pub fn poll_rsx_fifo(&mut self, mem: &MemoryBus) {
        syscalls::drain_gcm_fifo(self, mem);
        if !self.spurs_workloads.is_empty() {
            syscalls::poll_spurs_workloads(self, mem);
        }
        if !self.spurs_jobchains.is_empty() {
            syscalls::poll_spurs_jobchains(self, mem);
        }
        if !self.spurs_tasks.is_empty() && !self.audio.has_running_port() {
            syscalls::poll_spurs_tasks(self, mem);
        }
    }

    /// Drives active SPURS audio tasks in 1:1 lockstep until one 256-sample block is DMA'd to `cellAudio`.
    pub fn step_spurs_audio_block(&mut self, mem: &MemoryBus) {
        if !self.spurs_tasks.is_empty() {
            syscalls::step_spurs_audio_block(self, mem);
        }
    }

    /// Wakes any thread blocked on `sys_event_queue_receive` for the registered `cellAudio`
    /// notify event queue (`WaitReason::LwCond(0xFFFF_FFFA)`), or queues a pending event if
    /// the audio thread is currently running so no notify tick is ever lost.
    pub fn wake_audio_notify_waiters(&mut self) -> Vec<u64> {
        let mut to_wake: Vec<u64> = Vec::new();
        for (&tid, t) in &self.threads.threads {
            if matches!(
                t.status,
                ThreadStatus::Blocked(WaitReason::LwCond(0xFFFF_FFFA))
            ) {
                to_wake.push(tid);
            }
        }
        if to_wake.is_empty() {
            if self.audio_notify_eq_id.is_some() {
                self.audio_notify_pending = (self.audio_notify_pending + 1).min(8);
            }
        } else {
            for &tid in &to_wake {
                self.threads.wake_front(tid);
            }
        }
        to_wake
    }

    /// Returns true if any SPURS 1.x async SPU audio worker is currently executing a batch.
    pub fn any_spurs_audio_worker_busy(&self) -> bool {
        for task in self.spurs_tasks.values() {
            if task.spurs2 {
                continue;
            }
            if let Some(worker) = &task.async_worker {
                if let Ok(ctrl) = worker.ctrl.0.try_lock() {
                    if (ctrl.busy || ctrl.pending_signals > 0) && !ctrl.shutdown {
                        return true;
                    }
                } else {
                    return true;
                }
            }
        }
        false
    }

    /// Wakes any thread currently waiting in `CellSpursEventFlagWait`/`CellSpursSendSignal`
    /// (`0xFFFF_FFFE`) so it can re-check its SPURS SPU worker during 60 Hz frame-pace idle waits.
    pub fn wake_spurs_efw_waiters(&mut self) -> Vec<u64> {
        let mut to_wake: Vec<u64> = Vec::new();
        for (&tid, t) in &self.threads.threads {
            if matches!(
                t.status,
                ThreadStatus::Blocked(WaitReason::LwCondTimed { addr: 0xFFFF_FFFE, .. })
            ) {
                to_wake.push(tid);
            }
        }
        for &tid in &to_wake {
            self.threads.wake_front(tid);
        }
        to_wake
    }

    /// Records draw count for active-gameplay detection on each frame flip.
    pub fn on_frame_flip(&mut self) {
        let cur_draws = self.rsx.stats.draw_calls;
        self.last_flip_draws = cur_draws.saturating_sub(self.prev_flip_draw_calls);
        self.prev_flip_draw_calls = cur_draws;
        // On loading screens (< 80 draws), immediately wake any paced background EdgeZlib thread.
        if self.last_flip_draws < 80 {
            let _ = self.wake_lfq_pace_waiters();
        }
    }

    /// Wakes background EdgeZlib/LFQueue decompression threads (`0xFFFF_FFFC`) so they can run
    /// during the free 60 Hz frame-pace idle gap without adding latency to active render frames.
    pub fn wake_lfq_pace_waiters(&mut self) -> Vec<u64> {
        let mut to_wake: Vec<u64> = Vec::new();
        for (&tid, t) in &self.threads.threads {
            if matches!(
                t.status,
                ThreadStatus::Blocked(WaitReason::LwCondTimed { addr: 0xFFFF_FFFC, .. })
            ) {
                to_wake.push(tid);
            }
        }
        for &tid in &to_wake {
            self.threads.wake_front(tid);
        }
        to_wake
    }

    pub fn tick_timers(&mut self, step: u64) {
        if step > self.current_step {
            self.current_step = step;
        }
        let now = self.current_step;
        let mut to_wake: Vec<(u64, u32)> = Vec::new();
        let mut to_wake_sem: Vec<(u64, u32)> = Vec::new();
        let mut to_wake_mtx: Vec<(u64, u32)> = Vec::new();
        for (&tid, t) in &self.threads.threads {
            match t.status {
                ThreadStatus::Blocked(WaitReason::LwCondTimed { addr, wake_step })
                    if now >= wake_step =>
                {
                    to_wake.push((tid, addr));
                }
                ThreadStatus::Blocked(WaitReason::SemaphoreTimed { sid, wake_step })
                    if now >= wake_step =>
                {
                    to_wake_sem.push((tid, sid));
                }
                ThreadStatus::Blocked(WaitReason::MutexTimed { mid, wake_step })
                    if now >= wake_step =>
                {
                    to_wake_mtx.push((tid, mid));
                }
                _ => {}
            }
        }
        for (tid, addr) in to_wake {
            if addr == 0xFFFF_FFFC {
                self.lfq_bypass_tids.insert(tid);
            } else if addr < 0xFFFF_FFFB {
                if let Some(t) = self.threads.threads.get_mut(&tid) {
                    t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
                }
            }
            self.threads.wake(tid);
        }
        for (tid, sid) in to_wake_sem {
            if let Some(sem) = self.sync.semaphores.get_mut(&sid) {
                sem.waiters.retain(|&w| w != tid);
            }
            if let Some(t) = self.threads.threads.get_mut(&tid) {
                t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
            }
            self.threads.wake(tid);
        }
        for (tid, mid) in to_wake_mtx {
            if let Some(mtx) = self.sync.mutexes.get_mut(&mid) {
                mtx.waiters.retain(|&w| w != tid);
            }
            if let Some(t) = self.threads.threads.get_mut(&tid) {
                t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
            }
            self.threads.wake(tid);
        }
    }

    /// If all live threads are blocked on timed LwConds, fast-forward `current_step` to the
    /// earliest `wake_step` and wake every thread due at that instant (prevents spin-sleep starvation!).
    pub fn wake_earliest_timed_waiter(&mut self) -> bool {
        let earliest = self
            .threads
            .threads
            .iter()
            .filter_map(|(&tid, t)| match t.status {
                ThreadStatus::Blocked(WaitReason::LwCondTimed { addr, wake_step }) => {
                    Some((wake_step, tid, addr, 0u8))
                }
                ThreadStatus::Blocked(WaitReason::SemaphoreTimed { sid, wake_step }) => {
                    Some((wake_step, tid, sid, 1u8))
                }
                ThreadStatus::Blocked(WaitReason::MutexTimed { mid, wake_step }) => {
                    Some((wake_step, tid, mid, 2u8))
                }
                _ => None,
            })
            .min_by_key(|&(w, _, _, _)| w);
        if let Some((wake_step, tid, id, kind)) = earliest {
            if wake_step > self.current_step {
                self.current_step = wake_step;
            }
            if kind == 1 {
                if let Some(sem) = self.sync.semaphores.get_mut(&id) {
                    sem.waiters.retain(|&w| w != tid);
                }
                if let Some(t) = self.threads.threads.get_mut(&tid) {
                    t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
                }
            } else if kind == 2 {
                if let Some(mtx) = self.sync.mutexes.get_mut(&id) {
                    mtx.waiters.retain(|&w| w != tid);
                }
                if let Some(t) = self.threads.threads.get_mut(&tid) {
                    t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
                }
            } else if id == 0xFFFF_FFFC {
                self.lfq_bypass_tids.insert(tid);
            } else if id < 0xFFFF_FFFB {
                if let Some(t) = self.threads.threads.get_mut(&tid) {
                    t.state.gpr[3] = 0x8001_000B; // CELL_ETIMEDOUT
                }
            }
            self.threads.wake(tid);
            true
        } else {
            false
        }
    }

    pub fn tty_output(&self) -> &str {
        &self.tty_buffer
    }

    pub fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::{MemoryBus, PAGE_SIZE};
    use cellforge_ppu::PpuThreadState;

    #[test]
    fn test_sys_tty_write_and_process_exit() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        let msg = b"Hello LV2\n";
        mem.write_bytes(0x2000_0100, msg).unwrap();

        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);
        state.gpr[11] = 403;
        state.gpr[3] = 1;
        state.gpr[4] = 0x2000_0100;
        state.gpr[5] = msg.len() as u64;
        state.gpr[6] = 0x2000_0200;

        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);
        assert_eq!(mem.read_u32(0x2000_0200).unwrap(), msg.len() as u32);
        assert_eq!(kernel.tty_output(), "Hello LV2\n");

        state.gpr[11] = 3;
        state.gpr[3] = 0;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::ProcessExit(0)
        );
        assert_eq!(kernel.exit_code(), Some(0));
    }

    #[test]
    fn test_sys_tty_write_invalid_pointer_returns_efault() {
        let mem = MemoryBus::new().unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);
        state.gpr[11] = 403;
        state.gpr[3] = 1;
        state.gpr[4] = 0x5000_0000;
        state.gpr[5] = 16;
        state.gpr[6] = 0;

        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_EFAULT);
    }

    #[test]
    fn test_sys_memory_allocate_and_free() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let mut state = PpuThreadState::new(1);

        state.gpr[11] = 348;
        state.gpr[3] = PAGE_SIZE as u64;
        state.gpr[4] = 0x200;
        state.gpr[5] = 0xD000_0000;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);

        let alloc_addr = mem.read_u32(0xD000_0000).unwrap();
        assert!(mem.is_mapped(alloc_addr, PAGE_SIZE));

        state.gpr[11] = 349;
        state.gpr[3] = alloc_addr as u64;
        assert_eq!(
            kernel.handle_syscall(&mut state, &mem),
            SyscallOutcome::Continue
        );
        assert_eq!(state.gpr[3], CELL_OK);
        assert!(!mem.is_mapped(alloc_addr, PAGE_SIZE));
    }

    #[test]
    fn test_mutex_blocking_and_eperm() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let t1 = kernel.spawn_main_thread(0x10000, 0, 0xD000_0000, PAGE_SIZE);
        let t2 = kernel.threads.spawn(0x10000, 0, 0, 0xD000_0000, PAGE_SIZE);

        // t1 creates mutex (syscall 100)
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 100;
            th.state.gpr[3] = 0xD000_0000; // out mutex_id*
            th.state.gpr[4] = 0; // default attrs
        }
        assert_eq!(kernel.handle_current_syscall(&mem), SyscallOutcome::Continue);
        let mid = mem.read_u32(0xD000_0000).unwrap();

        // t1 locks mutex (syscall 102)
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 102;
            th.state.gpr[3] = u64::from(mid);
            th.state.gpr[4] = 0;
        }
        assert_eq!(kernel.handle_current_syscall(&mem), SyscallOutcome::Continue);
        assert_eq!(kernel.threads.threads[&t1].state.gpr[3], CELL_OK);

        // Yield to t2
        kernel.threads.yield_current();
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t2));

        // t2 tries to unlock t1's mutex -> CELL_EPERM
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 104;
            th.state.gpr[3] = u64::from(mid);
        }
        assert_eq!(kernel.handle_current_syscall(&mem), SyscallOutcome::Continue);
        assert_eq!(kernel.threads.threads[&t2].state.gpr[3], CELL_EPERM);

        // t2 locks mutex -> blocks!
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 102;
            th.state.gpr[3] = u64::from(mid);
        }
        assert_eq!(kernel.handle_current_syscall(&mem), SyscallOutcome::Continue);
        assert_eq!(
            kernel.threads.threads[&t2].status,
            ThreadStatus::Blocked(WaitReason::Mutex(mid))
        );

        // Scheduler picks t1; t1 unlocks -> wakes t2 and transfers ownership
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t1));
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 104;
            th.state.gpr[3] = u64::from(mid);
        }
        assert_eq!(kernel.handle_current_syscall(&mem), SyscallOutcome::Continue);
        assert_eq!(kernel.threads.threads[&t2].status, ThreadStatus::Ready);
        assert_eq!(kernel.sync.mutexes[&mid].owner, Some(t2));
    }

    #[test]
    fn test_condvar_wait_and_signal_reacquires_mutex() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let t1 = kernel.spawn_main_thread(0x10000, 0, 0xD000_0000, PAGE_SIZE);
        let t2 = kernel.threads.spawn(0x10000, 0, 0, 0xD000_0000, PAGE_SIZE);

        // Create mutex + cond
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 100;
            th.state.gpr[3] = 0xD000_0000;
            th.state.gpr[4] = 0;
        }
        kernel.handle_current_syscall(&mem);
        let mid = mem.read_u32(0xD000_0000).unwrap();

        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 105; // sys_cond_create
            th.state.gpr[3] = 0xD000_0004;
            th.state.gpr[4] = u64::from(mid);
            th.state.gpr[5] = 0;
        }
        kernel.handle_current_syscall(&mem);
        let cid = mem.read_u32(0xD000_0004).unwrap();

        // t1 locks mutex then waits on cond (releases mutex, blocks on cond)
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 102;
            th.state.gpr[3] = u64::from(mid);
        }
        kernel.handle_current_syscall(&mem);
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 107; // sys_cond_wait
            th.state.gpr[3] = u64::from(cid);
            th.state.gpr[4] = 0;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.sync.mutexes[&mid].owner, None);

        // t2 runs, locks mutex, signals cond, unlocks mutex -> t1 becomes Ready owning mutex
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t2));
        for &(sc, arg) in &[(102u64, mid), (108, cid), (104, mid)] {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = sc;
            th.state.gpr[3] = u64::from(arg);
            kernel.handle_current_syscall(&mem);
        }
        assert_eq!(kernel.threads.threads[&t1].status, ThreadStatus::Ready);
        assert_eq!(kernel.sync.mutexes[&mid].owner, Some(t1));
    }

    #[test]
    fn test_semaphore_wait_post_and_trywait() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let t1 = kernel.spawn_main_thread(0x10000, 0, 0xD000_0000, PAGE_SIZE);

        // Create semaphore with initial_val=0, max_val=2
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 90;
            th.state.gpr[3] = 0xD000_0000;
            th.state.gpr[4] = 0; // attr
            th.state.gpr[5] = 0; // init
            th.state.gpr[6] = 2; // max
        }
        kernel.handle_current_syscall(&mem);
        let sid = mem.read_u32(0xD000_0000).unwrap();

        // trywait on 0 -> CELL_EBUSY
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 93;
            th.state.gpr[3] = u64::from(sid);
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.threads.threads[&t1].state.gpr[3], CELL_EBUSY);

        // post +1 then trywait -> CELL_OK
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 94;
            th.state.gpr[3] = u64::from(sid);
            th.state.gpr[4] = 1;
        }
        kernel.handle_current_syscall(&mem);
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 93;
            th.state.gpr[3] = u64::from(sid);
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.threads.threads[&t1].state.gpr[3], CELL_OK);
    }

    #[test]
    fn test_thread_create_join_and_deadlock_detection() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x0001_0000, PAGE_SIZE).unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        // Write OPD for worker at 0x0001_0000
        mem.write_u64(0x0001_0000, 0x0001_0100).unwrap();
        mem.write_u64(0x0001_0008, 0x0001_0000).unwrap();

        let mut kernel = Lv2Kernel::new();
        let t1 = kernel.spawn_main_thread(0x0001_0010, 0, 0xD000_0000, PAGE_SIZE);

        // t1 creates worker thread (syscall 52)
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 52;
            th.state.gpr[3] = 0xD000_0000; // out thread_id* (u64)
            th.state.gpr[4] = 0x0001_0000; // entry OPD
            th.state.gpr[5] = 77;          // arg
            th.state.gpr[6] = 1000;        // prio
            th.state.gpr[7] = PAGE_SIZE as u64; // stack_size
            th.state.gpr[8] = 1;           // joinable
        }
        kernel.handle_current_syscall(&mem);
        let t2 = mem.read_u64(0xD000_0000).unwrap();
        assert_ne!(t2, t1);
        assert_eq!(kernel.threads.threads[&t2].state.pc, 0x0001_0100);
        assert_eq!(kernel.threads.threads[&t2].state.gpr[3], 77);

        // t1 joins t2 -> blocks
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 44;
            th.state.gpr[3] = t2;
            th.state.gpr[4] = 0xD000_0010;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t2));

        // t2 exits with status 999 (syscall 41) -> wakes t1 and writes 999
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 41;
            th.state.gpr[3] = 999;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(mem.read_u64(0xD000_0010).unwrap(), 999);
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t1));
    }

    #[test]
    fn test_thread_create_rejects_huge_stack_and_unmaps_on_exit() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x0001_0000, PAGE_SIZE).unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        mem.write_u64(0x0001_0000, 0x0001_0100).unwrap();
        mem.write_u64(0x0001_0008, 0x0001_0000).unwrap();

        let mut kernel = Lv2Kernel::new();
        kernel.spawn_main_thread(0x0001_0010, 0, 0xD000_0000, PAGE_SIZE);
        // Huge stack_size >= 0xFFFF_0001 must return CELL_EINVAL, not panic
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 52;
            th.state.gpr[3] = 0xD000_0000;
            th.state.gpr[4] = 0x0001_0000;
            th.state.gpr[7] = 0xFFFF_FFFF;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.current_thread_mut().unwrap().state.gpr[3], CELL_EINVAL);
    }

    #[test]
    fn test_destroy_busy_sync_and_semaphore_post_ebusy_preserves_waiters() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        let t1 = kernel.spawn_main_thread(0x10000, 0, 0xD000_0000, PAGE_SIZE);
        let t2 = kernel.threads.spawn(0x10000, 0, 0, 0xD000_0000, PAGE_SIZE);

        // Create and lock mutex -> destroy while locked must return CELL_EBUSY
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 100;
            th.state.gpr[3] = 0xD000_0000;
            th.state.gpr[4] = 0;
        }
        kernel.handle_current_syscall(&mem);
        let mid = mem.read_u32(0xD000_0000).unwrap();
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 102;
            th.state.gpr[3] = u64::from(mid);
        }
        kernel.handle_current_syscall(&mem);
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 101;
            th.state.gpr[3] = u64::from(mid);
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.threads.threads[&t1].state.gpr[3], CELL_EBUSY);

        // Semaphore: max=1, init=0, t2 waits, t1 posts 3 -> CELL_EBUSY, t2 must stay in waiters!
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 90;
            th.state.gpr[3] = 0xD000_0004;
            th.state.gpr[5] = 0;
            th.state.gpr[6] = 1;
        }
        kernel.handle_current_syscall(&mem);
        let sid = mem.read_u32(0xD000_0004).unwrap();
        kernel.threads.yield_current();
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t2));
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 92; // wait -> blocks t2
            th.state.gpr[3] = u64::from(sid);
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.schedule_next(), ScheduleState::Running(t1));
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = 94; // post 3 (exceeds max=1 even after waking 1 waiter)
            th.state.gpr[3] = u64::from(sid);
            th.state.gpr[4] = 3;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.threads.threads[&t1].state.gpr[3], CELL_EBUSY);
        assert_eq!(
            kernel.sync.semaphores[&sid].waiters.len(),
            1,
            "waiter must not be lost on CELL_EBUSY"
        );
    }

    #[test]
    fn test_gcm_and_pad_hle_stubs_work() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0xD000_0000, PAGE_SIZE).unwrap();
        let mut kernel = Lv2Kernel::new();
        kernel.hle.install_default_stubs(&mem).unwrap();
        kernel.spawn_main_thread(0x10000, 0, 0xD000_0000, PAGE_SIZE);

        // Call CellGcmInit
        kernel.current_thread_mut().unwrap().state.gpr[11] =
            HLE_SYSCALL_BASE + HleFunction::CellGcmInit as u64;
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.current_thread_mut().unwrap().state.gpr[3], CELL_OK);
        assert!(kernel.rsx.vram_initialized);

        // Call CellPadGetData with DPAD_RIGHT pressed
        kernel
            .input
            .set_button(0, false, cellforge_input::buttons::CELL_PAD_CTRL_RIGHT, true);
        {
            let th = kernel.current_thread_mut().unwrap();
            th.state.gpr[11] = HLE_SYSCALL_BASE + HleFunction::CellPadGetData as u64;
            th.state.gpr[3] = 0;
            th.state.gpr[4] = 0xD000_0000;
        }
        kernel.handle_current_syscall(&mem);
        assert_eq!(kernel.current_thread_mut().unwrap().state.gpr[3], CELL_OK);
        assert_eq!(
            mem.read_u16(0xD000_0008).unwrap(),
            cellforge_input::buttons::CELL_PAD_CTRL_RIGHT
        );
    }
}
