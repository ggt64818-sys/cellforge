use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct Lv2Mutex {
    pub owner: Option<u64>,
    pub recursive: bool,
    pub lock_count: u32,
    pub waiters: VecDeque<u64>,
}

#[derive(Debug, Clone)]
pub struct Lv2Cond {
    pub mutex_id: u32,
    pub waiters: VecDeque<u64>,
}

#[derive(Debug, Clone)]
pub struct Lv2Semaphore {
    pub count: i32,
    pub max_count: i32,
    pub waiters: VecDeque<u64>,
}

pub struct SyncTable {
    pub mutexes: HashMap<u32, Lv2Mutex>,
    pub conds: HashMap<u32, Lv2Cond>,
    pub semaphores: HashMap<u32, Lv2Semaphore>,
    next_id: u32,
}

impl Default for SyncTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SyncTable {
    pub fn new() -> Self {
        Self {
            mutexes: HashMap::new(),
            conds: HashMap::new(),
            semaphores: HashMap::new(),
            next_id: 1,
        }
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }
}
