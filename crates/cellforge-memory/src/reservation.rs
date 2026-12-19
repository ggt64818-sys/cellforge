use std::collections::HashMap;
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::Mutex;

pub const CACHE_LINE_MASK: u32 = !0x7F;

pub struct ReservationTable {
    active_count: AtomicUsize,
    entries: Mutex<HashMap<u32, u32>>, // thread_id -> 128-byte aligned address
}

impl ReservationTable {
    pub fn new() -> Self {
        Self {
            active_count: AtomicUsize::new(0),
            entries: Mutex::new(HashMap::new()),
        }
    }

    pub fn reserve(&self, thread_id: u32, addr: u32) {
        let line = addr & CACHE_LINE_MASK;
        let mut guard = self.entries.lock().unwrap();
        guard.insert(thread_id, line);
        self.active_count.store(guard.len(), Ordering::SeqCst);
    }

    #[inline]
    pub fn invalidate_range(&self, addr: u32, len: u32) {
        if len == 0 || self.active_count.load(Ordering::Acquire) == 0 {
            return;
        }
        fence(Ordering::SeqCst);
        if self.active_count.load(Ordering::SeqCst) == 0 {
            return;
        }
        let start_line = addr & CACHE_LINE_MASK;
        let end_line = addr.saturating_add(len - 1) & CACHE_LINE_MASK;
        let mut guard = self.entries.lock().unwrap();
        guard.retain(|_, line| *line < start_line || *line > end_line);
        self.active_count.store(guard.len(), Ordering::SeqCst);
    }

    #[inline]
    pub fn active_count_ptr(&self) -> *const usize {
        (&self.active_count as *const AtomicUsize).cast::<usize>()
    }

    #[inline]
    pub fn clear_thread(&self, thread_id: u32) {
        if self.active_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.entries.lock().unwrap();
        if guard.remove(&thread_id).is_some() {
            self.active_count.store(guard.len(), Ordering::SeqCst);
        }
    }

    pub fn try_commit<F>(&self, thread_id: u32, addr: u32, write_fn: F) -> bool
    where
        F: FnOnce(),
    {
        let line = addr & CACHE_LINE_MASK;
        let mut guard = self.entries.lock().unwrap();
        let valid = guard.get(&thread_id).copied() == Some(line);
        if valid {
            write_fn();
            guard.retain(|_, entry_line| *entry_line != line);
        } else {
            guard.remove(&thread_id);
        }
        self.active_count.store(guard.len(), Ordering::SeqCst);
        valid
    }
}
