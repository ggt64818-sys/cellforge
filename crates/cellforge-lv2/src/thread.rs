use std::collections::{BTreeMap, VecDeque};

use cellforge_ppu::PpuThreadState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitReason {
    Join(u64),
    Mutex(u32),
    MutexTimed {
        mid: u32,
        wake_step: u64,
    },
    Cond {
        cond_id: u32,
        mutex_id: u32,
        saved_lock_count: u32,
    },
    Semaphore(u32),
    SemaphoreTimed {
        sid: u32,
        wake_step: u64,
    },
    LwCond(u32),
    LwCondTimed {
        addr: u32,
        wake_step: u64,
    },
    LwMutex(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreadStatus {
    Ready,
    Blocked(WaitReason),
    Exited(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScheduleState {
    Running(u64),
    AllExited,
    Deadlock,
}

#[derive(Debug, Clone)]
pub struct Lv2Thread {
    pub id: u64,
    pub state: PpuThreadState,
    pub status: ThreadStatus,
    pub stack_addr: u32,
    pub stack_size: u32,
    pub owns_stack: bool,
    pub join_waiters: Vec<(u64, u32)>, // (waiter_tid, out_vptr_u64)
}

pub struct ThreadManager {
    pub threads: BTreeMap<u64, Lv2Thread>,
    pub ready_queue: VecDeque<u64>,
    pub current: Option<u64>,
    next_tid: u64,
    next_stack_addr: u32,
}

impl Default for ThreadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadManager {
    pub fn new() -> Self {
        Self {
            threads: BTreeMap::new(),
            ready_queue: VecDeque::new(),
            current: None,
            next_tid: 1,
            next_stack_addr: 0xD010_0000, // Reserve 0xD000_0000..0xD010_0000 for main thread stack
        }
    }

    pub fn alloc_stack_addr(&mut self, size: u32) -> Option<u32> {
        let addr = self.next_stack_addr;
        let end = u64::from(addr).checked_add(u64::from(size))?;
        if end > 0xFFFF_0000 {
            return None;
        }
        self.next_stack_addr = end as u32;
        Some(addr)
    }

    pub fn spawn(
        &mut self,
        entry_pc: u64,
        entry_toc: u64,
        arg: u64,
        stack_addr: u32,
        stack_size: u32,
    ) -> u64 {
        self.spawn_with_stack_ownership(entry_pc, entry_toc, arg, stack_addr, stack_size, false)
    }

    pub fn spawn_with_stack_ownership(
        &mut self,
        entry_pc: u64,
        entry_toc: u64,
        arg: u64,
        stack_addr: u32,
        stack_size: u32,
        owns_stack: bool,
    ) -> u64 {
        let tid = self.next_tid;
        self.next_tid += 1;
        let mut state = PpuThreadState::new(tid as u32);
        state.pc = entry_pc;
        state.gpr[1] = (u64::from(stack_addr) + u64::from(stack_size)).saturating_sub(0x100);
        state.gpr[2] = entry_toc;
        state.gpr[3] = arg;

        let thread = Lv2Thread {
            id: tid,
            state,
            status: ThreadStatus::Ready,
            stack_addr,
            stack_size,
            owns_stack,
            join_waiters: Vec::new(),
        };
        self.threads.insert(tid, thread);
        if self.current.is_none() {
            self.current = Some(tid);
        } else {
            self.ready_queue.push_back(tid);
        }
        tid
    }

    pub fn current_mut(&mut self) -> Option<&mut Lv2Thread> {
        let tid = self.current?;
        self.threads.get_mut(&tid)
    }

    pub fn yield_current(&mut self) {
        if let Some(tid) = self.current.take() {
            if let Some(t) = self.threads.get(&tid) {
                if t.status == ThreadStatus::Ready {
                    self.ready_queue.push_back(tid);
                }
            }
        }
    }

    pub fn block_current(&mut self, reason: WaitReason) -> Option<u64> {
        let tid = self.current.take()?;
        if let Some(t) = self.threads.get_mut(&tid) {
            t.status = ThreadStatus::Blocked(reason);
        }
        Some(tid)
    }

    pub fn wake(&mut self, tid: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            if matches!(t.status, ThreadStatus::Blocked(_)) {
                t.status = ThreadStatus::Ready;
                if self.current != Some(tid) && !self.ready_queue.contains(&tid) {
                    self.ready_queue.push_back(tid);
                }
            }
        }
    }

    /// Wakes a high-priority thread (e.g. `cellAudio` notify thread) to the front of the ready queue.
    pub fn wake_front(&mut self, tid: u64) {
        if let Some(t) = self.threads.get_mut(&tid) {
            if matches!(t.status, ThreadStatus::Blocked(_)) {
                t.status = ThreadStatus::Ready;
                if self.current != Some(tid) {
                    self.ready_queue.retain(|&id| id != tid);
                    self.ready_queue.push_front(tid);
                }
            }
        }
    }

    pub fn schedule_next(&mut self) -> ScheduleState {
        if let Some(tid) = self.current {
            if let Some(t) = self.threads.get(&tid) {
                if t.status == ThreadStatus::Ready {
                    return ScheduleState::Running(tid);
                }
            }
            self.current = None;
        }
        while let Some(tid) = self.ready_queue.pop_front() {
            if let Some(t) = self.threads.get(&tid) {
                if t.status == ThreadStatus::Ready {
                    self.current = Some(tid);
                    return ScheduleState::Running(tid);
                }
            }
        }
        let any_blocked = self
            .threads
            .values()
            .any(|t| matches!(t.status, ThreadStatus::Blocked(_)));
        if any_blocked {
            ScheduleState::Deadlock
        } else {
            ScheduleState::AllExited
        }
    }
}
