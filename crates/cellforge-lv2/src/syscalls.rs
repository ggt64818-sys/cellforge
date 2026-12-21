use std::collections::VecDeque;

use cellforge_memory::{MemoryBus, MAIN_RAM_BASE, PAGE_SIZE};
use cellforge_ppu::PpuThreadState;
use cellforge_rsx::{DisplayBuffer, RSX_VRAM_BASE, RSX_VRAM_INITIAL_SIZE};
use cellforge_spu::{SpuBackend, SpuInterpreter, SpuStepOutcome, SpuThreadState, SPU_LS_SIZE};

use crate::hle::{HleFunction, HLE_SYSCALL_BASE};
use crate::sync::{Lv2Cond, Lv2Mutex, Lv2Semaphore};
use crate::thread::{ThreadStatus, WaitReason};
use crate::vfs::{read_guest_cstring, write_cell_fs_stat};
use crate::{
    Lv2Kernel, SyscallOutcome, CELL_EBUSY, CELL_EFAULT, CELL_EINVAL, CELL_ENOMEM, CELL_EPERM,
    CELL_ESRCH, CELL_OK,
};

const SYS_MEMORY_PAGE_SIZE_64K: u64 = 0x200;
const SYS_MEMORY_PAGE_SIZE_1M: u64 = 0x400;
const MAIN_RAM_LIMIT: u64 = (MAIN_RAM_BASE as u64) + 0x1000_0000; // 256 MiB XDR RAM
const MAX_TTY_WRITE: u64 = 1024 * 1024;

pub fn dispatch_current(kernel: &mut Lv2Kernel, mem: &MemoryBus) -> SyscallOutcome {
    let Some(tid) = kernel.threads.current else {
        return SyscallOutcome::Continue;
    };
    let num = kernel.threads.threads[&tid].state.gpr[11];
    let args = [
        kernel.threads.threads[&tid].state.gpr[3],
        kernel.threads.threads[&tid].state.gpr[4],
        kernel.threads.threads[&tid].state.gpr[5],
        kernel.threads.threads[&tid].state.gpr[6],
        kernel.threads.threads[&tid].state.gpr[7],
        kernel.threads.threads[&tid].state.gpr[8],
    ];

    match num {
        // sys_process_get_sdk_version (25)
        25 => {
            let ret = if let Ok(addr) = u32::try_from(args[1]) {
                if addr != 0 && mem.write_u32(addr, 0x0045_0001).is_ok() {
                    CELL_OK
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_EFAULT
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_exit
        41 => {
            sys_ppu_thread_exit(kernel, tid, args[0], mem);
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_yield
        43 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            kernel.threads.yield_current();
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_join
        44 => {
            sys_ppu_thread_join(kernel, tid, args[0], args[1], mem);
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_detach (45) / sys_ppu_thread_set_priority (47)
        45 | 47 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_get_join_state (46)
        46 => {
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, 1);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_get_priority (48)
        48 => {
            if let Ok(out_addr) = u32::try_from(args[1]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, 1001);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_get_id
        49 => {
            let ret = if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.write_u64(out_addr, tid).is_ok() {
                    CELL_OK
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_EFAULT
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_ppu_thread_create
        52 => {
            let ret = sys_ppu_thread_create(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_timer_create (70): (*timer_id)
        70 => {
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, 1);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_timer_destroy (71) / get_information (72) / start (73) / stop (74) / connect/disconnect (75, 76)
        71..=76 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_semaphore_create
        90 => {
            let ret = sys_semaphore_create(kernel, args[0], args[2] as i32, args[3] as i32, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_semaphore_destroy
        91 => {
            let sid = args[0] as u32;
            let ret = match kernel.sync.semaphores.get(&sid) {
                None => CELL_ESRCH,
                Some(sem) if !sem.waiters.is_empty() => CELL_EBUSY,
                Some(_) => {
                    kernel.sync.semaphores.remove(&sid);
                    CELL_OK
                }
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_semaphore_wait
        92 => {
            sys_semaphore_wait(kernel, tid, args[0] as u32, args[1]);
            SyscallOutcome::Continue
        }
        // sys_semaphore_trywait
        93 => {
            let sid = args[0] as u32;
            let ret = if let Some(sem) = kernel.sync.semaphores.get_mut(&sid) {
                if sem.count > 0 {
                    sem.count -= 1;
                    CELL_OK
                } else {
                    CELL_EBUSY
                }
            } else {
                CELL_ESRCH
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_semaphore_post
        94 => {
            let ret = sys_semaphore_post(kernel, args[0] as u32, args[1] as i32);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mutex_create
        100 => {
            let ret = sys_mutex_create(kernel, args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mutex_destroy
        101 => {
            let mid = args[0] as u32;
            let has_cond = kernel.sync.conds.values().any(|c| c.mutex_id == mid);
            let ret = match kernel.sync.mutexes.get(&mid) {
                None => CELL_ESRCH,
                Some(m) if m.owner.is_some() || !m.waiters.is_empty() || has_cond => CELL_EBUSY,
                Some(_) => {
                    kernel.sync.mutexes.remove(&mid);
                    CELL_OK
                }
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mutex_lock
        102 => {
            sys_mutex_lock(kernel, tid, args[0] as u32);
            SyscallOutcome::Continue
        }
        // sys_mutex_trylock
        103 => {
            let ret = sys_mutex_trylock(kernel, tid, args[0] as u32);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mutex_unlock
        104 => {
            let ret = sys_mutex_unlock(kernel, tid, args[0] as u32);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_cond_create
        105 => {
            let ret = sys_cond_create(kernel, args[0], args[1] as u32, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_cond_destroy
        106 => {
            let cid = args[0] as u32;
            let ret = match kernel.sync.conds.get(&cid) {
                None => CELL_ESRCH,
                Some(c) if !c.waiters.is_empty() => CELL_EBUSY,
                Some(_) => {
                    kernel.sync.conds.remove(&cid);
                    CELL_OK
                }
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_cond_wait
        107 => {
            sys_cond_wait(kernel, tid, args[0] as u32);
            SyscallOutcome::Continue
        }
        // sys_cond_signal
        108 => {
            let ret = sys_cond_signal(kernel, args[0] as u32, false);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_cond_signal_all
        109 => {
            let ret = sys_cond_signal(kernel, args[0] as u32, true);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_timer_usleep (141) / sys_timer_sleep (142)
        n @ (141 | 142) => {
            drain_gcm_fifo(kernel, mem);
            if !kernel.spurs_jobchains.is_empty() {
                poll_spurs_jobchains(kernel, mem);
            }
            let usec = if n == 142 {
                args[0].saturating_mul(1_000_000)
            } else {
                args[0]
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            let has_other_active = kernel.threads.threads.iter().any(|(&other_tid, t)| {
                other_tid != tid
                    && matches!(
                        t.status,
                        ThreadStatus::Ready | ThreadStatus::Blocked(WaitReason::LwCondTimed { .. })
                    )
            });
            if has_other_active {
                let wait_steps = if usec > 0 {
                    usec.saturating_mul(200).clamp(50_000, 2_000_000)
                } else {
                    20_000
                };
                kernel.threads.block_current(WaitReason::LwCondTimed {
                    addr: 0xFFFF_FFFD,
                    wake_step: kernel.current_step.saturating_add(wait_steps),
                });
            } else {
                kernel.threads.yield_current();
            }
            SyscallOutcome::Continue
        }
        // sys_rwlock_create (120): (*rwlock_id, *attr)
        120 => {
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, 1);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_rwlock_destroy/rlock/tryrlock/runlock/wlock/trywlock/wunlock (121..=127)
        121..=127 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_queue_create (128): (*equeue_id, attr, key, size)
        128 => {
            let eq_id = kernel.next_eq_id;
            kernel.next_eq_id = kernel.next_eq_id.wrapping_add(1).max(1);
            kernel.event_queues.insert(eq_id, VecDeque::new());
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, eq_id);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_queue_destroy (129)
        129 => {
            kernel.event_queues.remove(&(args[0] as u32));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_queue_tryreceive (131) / drain (132)
        131 => {
            let eq_id = args[0] as u32;
            let mut count = 0u32;
            if let Some(q) = kernel.event_queues.get_mut(&eq_id) {
                let max_n = (args[2] as u32).min(64);
                if let Ok(base) = u32::try_from(args[1]) {
                    while count < max_n {
                        let Some(ev) = q.pop_front() else { break };
                        let addr = base.wrapping_add(count * 32);
                        if mem.is_mapped(addr, 32) {
                            let _ = mem.write_u64(addr, ev[0]);
                            let _ = mem.write_u64(addr + 8, ev[1]);
                            let _ = mem.write_u64(addr + 16, ev[2]);
                            let _ = mem.write_u64(addr + 24, ev[3]);
                        }
                        count += 1;
                    }
                }
            }
            if let Ok(out_num) = u32::try_from(args[3]) {
                if out_num != 0 && mem.is_mapped(out_num, 4) {
                    let _ = mem.write_u32(out_num, count);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        132 => {
            if let Some(q) = kernel.event_queues.get_mut(&(args[0] as u32)) {
                q.clear();
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_port_create (134): (*eport_id, port_type, name)
        134 => {
            let pid = kernel.next_port_id;
            kernel.next_port_id = kernel.next_port_id.wrapping_add(1).max(1);
            kernel.event_ports.insert(pid, (args[2], None));
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, pid);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_port_destroy (135)
        135 => {
            kernel.event_ports.remove(&(args[0] as u32));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_port_connect_local (136): (eport_id, equeue_id)
        136 => {
            let pid = args[0] as u32;
            let eq_id = args[1] as u32;
            if let Some(p) = kernel.event_ports.get_mut(&pid) {
                p.1 = Some(eq_id);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_port_disconnect (137)
        137 => {
            if let Some(p) = kernel.event_ports.get_mut(&(args[0] as u32)) {
                p.1 = None;
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_port_send (138): (eport_id, data1, data2, data3)
        138 => {
            let pid = args[0] as u32;
            if let Some(&(name, Some(eq_id))) = kernel.event_ports.get(&pid) {
                kernel
                    .event_queues
                    .entry(eq_id)
                    .or_default()
                    .push_back([name, args[1], args[2], args[3]]);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_event_queue_receive (130): (equeue_id, *event, timeout)
        130 => {
            let eq_id = args[0] as u32;
            let is_audio_eq = kernel.audio_notify_eq_id == Some(eq_id);
            if !is_audio_eq {
                if let Some(ev) = kernel.event_queues.get_mut(&eq_id).and_then(|q| q.pop_front()) {
                    if let Ok(ev_addr) = u32::try_from(args[1]) {
                        if ev_addr != 0 && mem.is_mapped(ev_addr, 32) {
                            let _ = mem.write_u64(ev_addr, ev[0]);
                            let _ = mem.write_u64(ev_addr + 8, ev[1]);
                            let _ = mem.write_u64(ev_addr + 16, ev[2]);
                            let _ = mem.write_u64(ev_addr + 24, ev[3]);
                        }
                    }
                    if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                        t.state.gpr[3] = CELL_OK;
                        t.state.gpr[4] = ev[0];
                        t.state.gpr[5] = ev[1];
                        t.state.gpr[6] = ev[2];
                        t.state.gpr[7] = ev[3];
                    }
                    return SyscallOutcome::Continue;
                }
            }
            if let Ok(ev_addr) = u32::try_from(args[1]) {
                if ev_addr != 0 && mem.is_mapped(ev_addr, 32) {
                    let _ = mem.write_bytes(ev_addr, &[0u8; 32]);
                }
            }
            let has_other_active = kernel.threads.threads.iter().any(|(&other_tid, t)| {
                other_tid != tid
                    && matches!(
                        t.status,
                        ThreadStatus::Ready | ThreadStatus::Blocked(WaitReason::LwCondTimed { .. })
                    )
            });
            if is_audio_eq {
                kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                if kernel.audio_notify_pending > 0 {
                    kernel.audio_notify_pending -= 1;
                } else if has_other_active {
                    kernel.threads.block_current(WaitReason::LwCond(0xFFFF_FFFA));
                } else {
                    kernel.threads.yield_current();
                }
            } else if has_other_active {
                let wait = if args[2] == 0 {
                    // Re-execute sc 130 upon wakeup so queued events from sys_event_port_send are delivered
                    if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                        t.state.pc = t.state.pc.wrapping_sub(4);
                    }
                    500_000
                } else {
                    kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                    args[2].clamp(10_000, 1_000_000)
                };
                kernel.threads.block_current(WaitReason::LwCondTimed {
                    addr: 0xFFFF_FFFE,
                    wake_step: kernel.current_step.saturating_add(wait),
                });
            } else {
                kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                kernel.threads.yield_current();
            }
            SyscallOutcome::Continue
        }
        // sys_time_get_timezone (144): (*timezone, *summertime)
        144 => {
            if let Ok(tz_addr) = u32::try_from(args[0]) {
                if tz_addr != 0 && mem.is_mapped(tz_addr, 4) {
                    let _ = mem.write_u32(tz_addr, 0);
                }
            }
            if let Ok(st_addr) = u32::try_from(args[1]) {
                if st_addr != 0 && mem.is_mapped(st_addr, 4) {
                    let _ = mem.write_u32(st_addr, 0);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_time_get_current_time (145)
        145 => {
            let ret = sys_time_get_current_time(args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_time_get_timebase_frequency (147) -> 79.8 MHz Cell PPU timebase
        147 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = 79_800_000;
            SyscallOutcome::Continue
        }
        // sys_memory_container_create (324) / create2 (341): (*cid, size)
        324 | 341 => {
            if let Ok(cid_addr) = u32::try_from(args[0]) {
                if cid_addr != 0 && mem.is_mapped(cid_addr, 4) {
                    let _ = mem.write_u32(cid_addr, 1);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_memory_container_destroy (325) / destroy2 (342)
        325 | 342 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_memory_container_get_size (343): (*mem_info, cid)
        343 => {
            let ret = sys_memory_get_user_memory_size(kernel, args[0], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_memory_allocate_from_container (350): (size, cid, flags, *alloc_addr)
        350 => {
            let mut tmp = kernel.threads.threads[&tid].state.clone();
            tmp.gpr[4] = args[2];
            tmp.gpr[5] = args[3];
            let ret = sys_memory_allocate(kernel, &tmp, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mmapper_allocate_address (330): (size, flags, alignment, *alloc_addr)
        330 => {
            let ret = sys_mmapper_allocate_address(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mmapper_free_address (331): (start_addr)
        331 => {
            let addr = args[0] as u32;
            kernel.mmapper_addrs.remove(&addr);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_mmapper_allocate_shared_memory (332): (ipc_key, size, flags, *mem_id)
        332 => {
            let ret = sys_mmapper_allocate_shared_memory(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mmapper_set_shared_memory_flag (333)
        333 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_mmapper_map_shared_memory (334): (start_addr, mem_id, flags)
        334 => {
            let ret = sys_mmapper_map_shared_memory(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mmapper_unmap_shared_memory (335)
        335 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_mmapper_change_address_access_right (336)
        336 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_mmapper_search_and_map (337): (start_addr, mem_id, flags, *alloc_addr)
        337 => {
            let ret = sys_mmapper_search_and_map(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_mmapper_get_shared_memory_attribute (338) / free_shared_memory (339)
        338 | 339 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_memory_get_user_memory_size (352)
        352 => {
            let ret = sys_memory_get_user_memory_size(kernel, args[0], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_memory_get_page_attribute (353)
        353 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_spu_initialize (169)
        169 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_spu_thread_initialize (172): (out_id*, img_ls_addr, img_len, entry_pc)
        172 => {
            let ret = sys_spu_thread_initialize(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_spu_thread_group_start (173): (spu_id, max_steps) -> runs SPU thread synchronously
        173 => {
            let ret = sys_spu_thread_run(kernel, args[0] as u32, args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // sys_spu_thread_read_ls (181) / write_ls (182) / write_spu_mb (190) / 254
        181 => {
            if let Ok(out_addr) = u32::try_from(args[2]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 8) {
                    let _ = mem.write_u64(out_addr, 0);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        182 | 190 | 254 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_tty_read (402)
        402 => {
            if let Ok(out_addr) = u32::try_from(args[3]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 4) {
                    let _ = mem.write_u32(out_addr, 0);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // sys_ss_get_open_psid (872)
        872 => {
            if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 16) {
                    let _ = mem.write_u64(out_addr, 0x4345_4C4C_464F_5247);
                    let _ = mem.write_u64(out_addr + 8, 0x4550_5333_3030_3031);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        // cellFs syscalls (801..=818)
        801 => {
            let ret = sys_fs_open(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        802 => {
            let ret = sys_fs_read(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        803 => {
            let ret = sys_fs_write(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        804 => {
            let ret = match kernel.vfs.close(args[0] as u32) {
                Ok(()) => CELL_OK,
                Err(code) => code,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        808 => {
            let ret = sys_fs_stat(kernel, args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        809 => {
            let ret = match kernel.vfs.fstat(args[0] as u32) {
                Ok((mode, size)) => write_cell_fs_stat(mem, args[1], mode, size),
                Err(code) => code,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        818 => {
            let ret = sys_fs_lseek(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        // syscall_988 (PS3 CRT debug/exit hook -> CELL_OK)
        988 => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        n if n >= HLE_SYSCALL_BASE => dispatch_hle(kernel, tid, n, args, mem),
        _ => {
            let mut state = kernel.threads.threads[&tid].state.clone();
            let outcome = dispatch(kernel, &mut state, mem);
            if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                t.state = state;
            }
            outcome
        }
    }
}

pub fn dispatch(
    kernel: &mut Lv2Kernel,
    state: &mut PpuThreadState,
    mem: &MemoryBus,
) -> SyscallOutcome {
    let num = state.gpr[11];
    match num {
        1 => {
            state.gpr[3] = 1;
            SyscallOutcome::Continue
        }
        3 => {
            let code = state.gpr[3] as i32;
            kernel.exit_code = Some(code);
            SyscallOutcome::ProcessExit(code)
        }
        348 => {
            state.gpr[3] = sys_memory_allocate(kernel, state, mem);
            SyscallOutcome::Continue
        }
        349 => {
            state.gpr[3] = sys_memory_free(kernel, state, mem);
            SyscallOutcome::Continue
        }
        403 => {
            state.gpr[3] = sys_tty_write(kernel, state, mem);
            SyscallOutcome::Continue
        }
        other => SyscallOutcome::Unhandled(other),
    }
}

fn sys_ppu_thread_create(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let Ok(out_tid_addr) = u32::try_from(args[0]) else {
        return CELL_EFAULT;
    };
    let Ok(entry_opd_addr) = u32::try_from(args[1]) else {
        return CELL_EFAULT;
    };
    if out_tid_addr == 0 || !mem.is_mapped(out_tid_addr, 8) {
        return CELL_EFAULT;
    }

    let mut opd = [0u8; 16];
    if mem.read_bytes(entry_opd_addr, &mut opd).is_err() {
        return CELL_EFAULT;
    }
    let w0 = u32::from_be_bytes(opd[0..4].try_into().unwrap());
    let w1 = u32::from_be_bytes(opd[4..8].try_into().unwrap());
    let (entry_pc, entry_toc) = if w0 != 0 {
        (u64::from(w0), u64::from(w1))
    } else {
        (
            u64::from_be_bytes(opd[0..8].try_into().unwrap()),
            u64::from_be_bytes(opd[8..16].try_into().unwrap()),
        )
    };
    let arg = args[2];
    let Ok(raw_stack) = u32::try_from(args[4]) else {
        return CELL_EINVAL;
    };
    let stack_size = if raw_stack == 0 {
        PAGE_SIZE
    } else {
        let Some(aligned) = raw_stack
            .checked_add(PAGE_SIZE - 1)
            .map(|v| v & !(PAGE_SIZE - 1))
        else {
            return CELL_EINVAL;
        };
        if aligned > 0x0400_0000 {
            return CELL_EINVAL; // Cap single thread stack at 64 MiB
        }
        aligned
    };
    let Some(stack_addr) = kernel.threads.alloc_stack_addr(stack_size) else {
        return CELL_ENOMEM;
    };
    if mem.map_region(stack_addr, stack_size).is_err() {
        return CELL_ENOMEM;
    }

    let new_tid = kernel
        .threads
        .spawn_with_stack_ownership(entry_pc, entry_toc, arg, stack_addr, stack_size, true);
    if let Some(child_r13) = kernel.alloc_thread_tls(mem) {
        if let Some(nt) = kernel.threads.threads.get_mut(&new_tid) {
            nt.state.gpr[13] = child_r13;
        }
    }
    if mem.write_u64(out_tid_addr, new_tid).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_ppu_thread_exit(kernel: &mut Lv2Kernel, tid: u64, status: u64, mem: &MemoryBus) {
    let (waiters, stack_to_free) = if let Some(t) = kernel.threads.threads.get_mut(&tid) {
        t.status = ThreadStatus::Exited(status);
        let stack = if t.owns_stack {
            t.owns_stack = false;
            Some((t.stack_addr, t.stack_size))
        } else {
            None
        };
        (std::mem::take(&mut t.join_waiters), stack)
    } else {
        (Vec::new(), None)
    };
    if let Some((addr, size)) = stack_to_free {
        let _ = mem.unmap_region(addr, size);
    }
    if kernel.threads.current == Some(tid) {
        kernel.threads.current = None;
    }
    for (waiter_tid, out_vptr) in waiters {
        let ret = if out_vptr != 0 {
            if mem.write_u64(out_vptr, status).is_ok() {
                CELL_OK
            } else {
                CELL_EFAULT
            }
        } else {
            CELL_OK
        };
        if let Some(w) = kernel.threads.threads.get_mut(&waiter_tid) {
            w.state.gpr[3] = ret;
        }
        kernel.threads.wake(waiter_tid);
    }
}

fn sys_ppu_thread_join(
    kernel: &mut Lv2Kernel,
    tid: u64,
    target_tid: u64,
    out_vptr_u64: u64,
    mem: &MemoryBus,
) {
    let Ok(out_vptr) = u32::try_from(out_vptr_u64) else {
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_EFAULT;
        return;
    };
    let target_status = kernel.threads.threads.get(&target_tid).map(|t| t.status);
    match target_status {
        None => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_ESRCH;
        }
        Some(ThreadStatus::Exited(status)) => {
            let ret = if out_vptr != 0 {
                if mem.write_u64(out_vptr, status).is_ok() {
                    CELL_OK
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_OK
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
        }
        Some(_) => {
            kernel
                .threads
                .threads
                .get_mut(&target_tid)
                .unwrap()
                .join_waiters
                .push((tid, out_vptr));
            kernel.threads.block_current(WaitReason::Join(target_tid));
        }
    }
}

fn sys_mutex_create(
    kernel: &mut Lv2Kernel,
    out_ptr: u64,
    attr_ptr: u64,
    mem: &MemoryBus,
) -> u64 {
    let Ok(out_addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if out_addr == 0 || !mem.is_mapped(out_addr, 4) {
        return CELL_EFAULT;
    }
    let recursive = if attr_ptr != 0 {
        u32::try_from(attr_ptr)
            .ok()
            .and_then(|a| mem.read_u32(a.wrapping_add(4)).ok())
            .map(|r| r == 0x10) // SYS_SYNC_RECURSIVE
            .unwrap_or(false)
    } else {
        false
    };
    let id = kernel.sync.alloc_id();
    kernel.sync.mutexes.insert(
        id,
        Lv2Mutex {
            owner: None,
            recursive,
            lock_count: 0,
            waiters: VecDeque::new(),
        },
    );
    if mem.write_u32(out_addr, id).is_err() {
        kernel.sync.mutexes.remove(&id);
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_mutex_lock(kernel: &mut Lv2Kernel, tid: u64, mid: u32) {
    let Some(mtx) = kernel.sync.mutexes.get_mut(&mid) else {
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_ESRCH;
        return;
    };
    match mtx.owner {
        None => {
            mtx.owner = Some(tid);
            mtx.lock_count = 1;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
        }
        Some(owner) if owner == tid => {
            if mtx.recursive {
                mtx.lock_count += 1;
                kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            } else {
                // Non-recursive self-lock blocks (deadlock in PS3 LV2)
                mtx.waiters.push_back(tid);
                kernel.threads.block_current(WaitReason::Mutex(mid));
            }
        }
        Some(_) => {
            mtx.waiters.push_back(tid);
            kernel.threads.block_current(WaitReason::Mutex(mid));
        }
    }
}

fn sys_mutex_trylock(kernel: &mut Lv2Kernel, tid: u64, mid: u32) -> u64 {
    let Some(mtx) = kernel.sync.mutexes.get_mut(&mid) else {
        return CELL_ESRCH;
    };
    match mtx.owner {
        None => {
            mtx.owner = Some(tid);
            mtx.lock_count = 1;
            CELL_OK
        }
        Some(owner) if owner == tid && mtx.recursive => {
            mtx.lock_count += 1;
            CELL_OK
        }
        Some(_) => CELL_EBUSY,
    }
}

fn release_mutex_internal(kernel: &mut Lv2Kernel, tid: u64, mid: u32) -> Result<(), u64> {
    let next_owner = {
        let Some(mtx) = kernel.sync.mutexes.get_mut(&mid) else {
            return Err(CELL_ESRCH);
        };
        if mtx.owner != Some(tid) {
            return Err(CELL_EPERM);
        }
        if mtx.lock_count > 1 {
            mtx.lock_count -= 1;
            return Ok(());
        }
        if let Some(waiter) = mtx.waiters.pop_front() {
            mtx.owner = Some(waiter);
            mtx.lock_count = 1;
            Some(waiter)
        } else {
            mtx.owner = None;
            mtx.lock_count = 0;
            None
        }
    };
    if let Some(waiter) = next_owner {
        if let Some(w) = kernel.threads.threads.get_mut(&waiter) {
            w.state.gpr[3] = CELL_OK;
        }
        kernel.threads.wake(waiter);
    }
    Ok(())
}

fn sys_mutex_unlock(kernel: &mut Lv2Kernel, tid: u64, mid: u32) -> u64 {
    match release_mutex_internal(kernel, tid, mid) {
        Ok(()) => CELL_OK,
        Err(code) => code,
    }
}

fn sys_cond_create(kernel: &mut Lv2Kernel, out_ptr: u64, mid: u32, mem: &MemoryBus) -> u64 {
    if !kernel.sync.mutexes.contains_key(&mid) {
        return CELL_ESRCH;
    }
    let Ok(out_addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if out_addr == 0 || !mem.is_mapped(out_addr, 4) {
        return CELL_EFAULT;
    }
    let id = kernel.sync.alloc_id();
    kernel.sync.conds.insert(
        id,
        Lv2Cond {
            mutex_id: mid,
            waiters: VecDeque::new(),
        },
    );
    if mem.write_u32(out_addr, id).is_err() {
        kernel.sync.conds.remove(&id);
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_cond_wait(kernel: &mut Lv2Kernel, tid: u64, cid: u32) {
    let Some(mid) = kernel.sync.conds.get(&cid).map(|c| c.mutex_id) else {
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_ESRCH;
        return;
    };
    // Fully release the mutex (including recursive lock_count) and restore on wake
    let saved_lock_count = {
        let Some(mtx) = kernel.sync.mutexes.get_mut(&mid) else {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_ESRCH;
            return;
        };
        if mtx.owner != Some(tid) {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_EPERM;
            return;
        }
        let saved = mtx.lock_count.max(1);
        mtx.lock_count = 1;
        saved
    };
    if let Err(code) = release_mutex_internal(kernel, tid, mid) {
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = code;
        return;
    }
    kernel.sync.conds.get_mut(&cid).unwrap().waiters.push_back(tid);
    kernel.threads.block_current(WaitReason::Cond {
        cond_id: cid,
        mutex_id: mid,
        saved_lock_count,
    });
}

fn sys_cond_signal(kernel: &mut Lv2Kernel, cid: u32, all: bool) -> u64 {
    let (mid, woken) = {
        let Some(cond) = kernel.sync.conds.get_mut(&cid) else {
            return CELL_ESRCH;
        };
        let mut list = Vec::new();
        if all {
            while let Some(w) = cond.waiters.pop_front() {
                list.push(w);
            }
        } else if let Some(w) = cond.waiters.pop_front() {
            list.push(w);
        }
        (cond.mutex_id, list)
    };

    for waiter in woken {
        let saved_count = match kernel.threads.threads.get(&waiter).map(|t| t.status) {
            Some(ThreadStatus::Blocked(WaitReason::Cond {
                saved_lock_count, ..
            })) => saved_lock_count,
            _ => 1,
        };
        let acquired = if let Some(mtx) = kernel.sync.mutexes.get_mut(&mid) {
            if mtx.owner.is_none() {
                mtx.owner = Some(waiter);
                mtx.lock_count = saved_count;
                true
            } else {
                mtx.waiters.push_back(waiter);
                false
            }
        } else {
            false
        };

        if acquired {
            if let Some(w) = kernel.threads.threads.get_mut(&waiter) {
                w.state.gpr[3] = CELL_OK;
            }
            kernel.threads.wake(waiter);
        } else if let Some(w) = kernel.threads.threads.get_mut(&waiter) {
            w.status = ThreadStatus::Blocked(WaitReason::Mutex(mid));
        }
    }
    CELL_OK
}

fn sys_semaphore_create(
    kernel: &mut Lv2Kernel,
    out_ptr: u64,
    initial: i32,
    max_val: i32,
    mem: &MemoryBus,
) -> u64 {
    if initial < 0 || max_val <= 0 || initial > max_val {
        return CELL_EINVAL;
    }
    let Ok(out_addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if out_addr == 0 || !mem.is_mapped(out_addr, 4) {
        return CELL_EFAULT;
    }
    let id = kernel.sync.alloc_id();
    kernel.sync.semaphores.insert(
        id,
        Lv2Semaphore {
            count: initial,
            max_count: max_val,
            waiters: VecDeque::new(),
        },
    );
    if mem.write_u32(out_addr, id).is_err() {
        kernel.sync.semaphores.remove(&id);
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_semaphore_wait(kernel: &mut Lv2Kernel, tid: u64, sid: u32, timeout_usec: u64) {
    let Some(sem) = kernel.sync.semaphores.get_mut(&sid) else {
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_ESRCH;
        return;
    };
    if sem.count > 0 {
        sem.count -= 1;
        kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
    } else {
        sem.waiters.push_back(tid);
        if timeout_usec > 0 {
            let wait_steps = timeout_usec.saturating_mul(200).clamp(50_000, 2_000_000);
            kernel.threads.block_current(WaitReason::SemaphoreTimed {
                sid,
                wake_step: kernel.current_step.saturating_add(wait_steps),
            });
        } else {
            kernel.threads.block_current(WaitReason::Semaphore(sid));
        }
    }
}

fn sys_semaphore_post(kernel: &mut Lv2Kernel, sid: u32, count: i32) -> u64 {
    if count <= 0 {
        return CELL_EINVAL;
    }
    let mut to_wake = Vec::new();
    {
        let Some(sem) = kernel.sync.semaphores.get_mut(&sid) else {
            return CELL_ESRCH;
        };
        let wake_count = (count as usize).min(sem.waiters.len());
        let surplus = count - (wake_count as i32);
        // Validate capacity BEFORE popping any waiters so CELL_EBUSY never loses waiters
        let Some(new_count) = sem.count.checked_add(surplus) else {
            return CELL_EBUSY;
        };
        if new_count > sem.max_count {
            return CELL_EBUSY;
        }
        for _ in 0..wake_count {
            if let Some(waiter) = sem.waiters.pop_front() {
                to_wake.push(waiter);
            }
        }
        sem.count = new_count;
    }
    for waiter in to_wake {
        if let Some(w) = kernel.threads.threads.get_mut(&waiter) {
            w.state.gpr[3] = CELL_OK;
        }
        kernel.threads.wake(waiter);
    }
    CELL_OK
}

fn sys_memory_allocate(
    kernel: &mut Lv2Kernel,
    state: &PpuThreadState,
    mem: &MemoryBus,
) -> u64 {
    let size = state.gpr[3];
    let flags = state.gpr[4];
    let out_ptr = state.gpr[5];

    let align: u64 = match flags {
        SYS_MEMORY_PAGE_SIZE_64K => u64::from(PAGE_SIZE),
        SYS_MEMORY_PAGE_SIZE_1M => 0x10_0000,
        _ => return CELL_EINVAL,
    };

    if size == 0 || (size % align) != 0 || size > u64::from(u32::MAX) {
        return CELL_EINVAL;
    }

    let Ok(out_addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if out_addr == 0 || !mem.is_mapped(out_addr, 4) {
        return CELL_EFAULT;
    }

    let aligned_base = (u64::from(kernel.next_alloc) + align - 1) & !(align - 1);
    let end = aligned_base.saturating_add(size);
    if end > MAIN_RAM_LIMIT {
        return CELL_ENOMEM;
    }

    let base_u32 = aligned_base as u32;
    let size_u32 = size as u32;
    if mem.map_region(base_u32, size_u32).is_err() {
        return CELL_ENOMEM;
    }

    if mem.write_u32(out_addr, base_u32).is_err() {
        let _ = mem.unmap_region(base_u32, size_u32);
        return CELL_EFAULT;
    }

    kernel.allocations.insert(base_u32, size_u32);
    kernel.next_alloc = end as u32;
    CELL_OK
}

fn sys_memory_free(kernel: &mut Lv2Kernel, state: &PpuThreadState, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(state.gpr[3]) else {
        return CELL_EINVAL;
    };
    let Some(size) = kernel.allocations.remove(&addr) else {
        return CELL_EINVAL;
    };
    if mem.unmap_region(addr, size).is_err() {
        return CELL_EINVAL;
    }
    CELL_OK
}

fn sys_tty_write(kernel: &mut Lv2Kernel, state: &PpuThreadState, mem: &MemoryBus) -> u64 {
    let _channel = state.gpr[3];
    let buf_ptr = state.gpr[4];
    let len = state.gpr[5];
    let written_ptr = state.gpr[6];

    if len > MAX_TTY_WRITE {
        return CELL_EFAULT;
    }
    let Ok(buf_addr) = u32::try_from(buf_ptr) else {
        return CELL_EFAULT;
    };
    let len_u32 = len as u32;
    if len_u32 > 0 && !mem.is_mapped(buf_addr, len_u32) {
        return CELL_EFAULT;
    }

    let mut data = vec![0u8; len_u32 as usize];
    if len_u32 > 0 && mem.read_bytes(buf_addr, &mut data).is_err() {
        return CELL_EFAULT;
    }

    if written_ptr != 0 {
        let Ok(written_addr) = u32::try_from(written_ptr) else {
            return CELL_EFAULT;
        };
        if mem.write_u32(written_addr, len_u32).is_err() {
            return CELL_EFAULT;
        }
    }

    kernel.tty_buffer.push_str(&String::from_utf8_lossy(&data));
    CELL_OK
}

fn dispatch_hle(
    kernel: &mut Lv2Kernel,
    tid: u64,
    num: u64,
    args: [u64; 6],
    mem: &MemoryBus,
) -> SyscallOutcome {
    let sample_frame = (2500..=2505).contains(&kernel.rsx.stats.flip_count);
    let Some(func) = HleFunction::from_syscall_num(num) else {
        if let Some((module, nid)) = kernel.hle.lookup_unresolved(num) {
            let module = module.to_owned();
            if sample_frame {
                *kernel
                    .frame_hle_counts
                    .entry(format!("UNRES:{module}::0x{nid:08X}"))
                    .or_insert(0) += 1;
            }
            if kernel.logged_unresolved.insert(num) {
                eprintln!("[HLE-STUB] unresolved {module}::0x{nid:08X} -> returning CELL_OK");
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            return SyscallOutcome::Continue;
        }
        return SyscallOutcome::Unhandled(num);
    };
    if sample_frame {
        *kernel
            .frame_hle_counts
            .entry(format!("{func:?}"))
            .or_insert(0) += 1;
    }
    match func {
        HleFunction::CellSysutilCheckCallback => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsOpen => {
            let ret = sys_fs_open(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsRead => {
            let ret = sys_fs_read(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsWrite => {
            let ret = sys_fs_write(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsClose => {
            let ret = match kernel.vfs.close(args[0] as u32) {
                Ok(()) => CELL_OK,
                Err(code) => code,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsLseek => {
            let ret = sys_fs_lseek(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsStat => {
            let ret = sys_fs_stat(kernel, args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::SysProcessExit => {
            let code = args[0] as i32;
            kernel.exit_code = Some(code);
            SyscallOutcome::ProcessExit(code)
        }
        HleFunction::SysPpuThreadExit => {
            sys_ppu_thread_exit(kernel, tid, args[0], mem);
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmInit => {
            let ret = hle_gcm_init(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmGetConfiguration => {
            let ret = hle_gcm_get_config(kernel, args[0], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmSetDisplayBuffer => {
            let buf = DisplayBuffer {
                offset: args[1] as u32,
                pitch: args[2] as u32,
                width: args[3] as u32,
                height: args[4] as u32,
            };
            let ret = match kernel.rsx.set_display_buffer(u32::from(args[0] as u8), buf) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_EINVAL,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmSetFlip => {
            drain_gcm_fifo(kernel, mem);
            let ret = match kernel.rsx.flip(mem, u32::from(args[0] as u8)) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_EINVAL,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmGetFlipStatus => {
            drain_gcm_fifo(kernel, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] =
                u64::from(kernel.rsx.flip_status);
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmResetFlipStatus => {
            kernel.rsx.flip_status = 1;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmSetWaitFlip => {
            drain_gcm_fifo(kernel, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellPadInit | HleFunction::CellPadEnd => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellPadGetData => {
            let port = (args[0] as u32) as usize;
            let ret = match kernel.input.write_cell_pad_data(port, mem, args[1]) {
                Ok(()) => CELL_OK,
                Err(code) => code,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellPadGetInfo2 => {
            let ret = hle_pad_get_info2(kernel, args[0], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioInit => {
            let ret = match kernel.audio.init(mem) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_ENOMEM,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioQuit => {
            kernel.audio.quit();
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioPortOpen => {
            let ret = hle_audio_port_open(kernel, args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioPortStart => {
            let ret = match kernel.audio.port_start(args[0] as u32) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_EINVAL,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioPortStop => {
            let ret = match kernel.audio.port_stop(args[0] as u32) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_EINVAL,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioPortClose => {
            let ret = match kernel.audio.port_close(args[0] as u32) {
                Ok(()) => CELL_OK,
                Err(_) => CELL_EINVAL,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioGetPortConfig => {
            let ret = hle_audio_get_port_config(kernel, args[0] as u32, args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioCreateNotifyEventQueue => {
            // cellAudioCreateNotifyEventQueue(sys_event_queue_t* id, u64* key)
            const AUDIO_NOTIFY_EQ_ID: u32 = 0x0000_A001;
            const AUDIO_NOTIFY_EQ_KEY: u64 = 0x8000_0000_0000_A001;
            let mut ret = CELL_OK;
            if let Ok(id_addr) = u32::try_from(args[0]) {
                if id_addr != 0 && mem.write_u32(id_addr, AUDIO_NOTIFY_EQ_ID).is_err() {
                    ret = CELL_EFAULT;
                }
            }
            if ret == CELL_OK {
                if let Ok(key_addr) = u32::try_from(args[1]) {
                    if key_addr != 0 && mem.write_u64(key_addr, AUDIO_NOTIFY_EQ_KEY).is_err() {
                        ret = CELL_EFAULT;
                    }
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioSetNotifyEventQueue => {
            kernel.audio_notify_eq_id = Some(0x0000_A001);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioRemoveNotifyEventQueue => {
            kernel.audio_notify_eq_id = None;
            kernel.audio_notify_pending = 0;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioSetPortLevel => {
            // cellAudioSetPortLevel(u32 portNum, float level) — float passed in fpr[1]
            let port = args[0] as u32;
            let level = kernel.threads.threads[&tid].state.fpr[1] as f32;
            let _ = kernel.audio.set_port_level(port, level);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioGetPortTimestamp => {
            // cellAudioGetPortTimestamp(u32 portNum, u64 tag, u64* stamp)
            if let Ok(out_addr) = u32::try_from(args[2]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 8) {
                    let ts = kernel.audio.blocks_mixed.saturating_mul(5_333);
                    let _ = mem.write_u64(out_addr, ts);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioGetPortBlockTag => {
            // cellAudioGetPortBlockTag(u32 portNum, u64 blockNo, u64* tag)
            if let Ok(out_addr) = u32::try_from(args[2]) {
                if out_addr != 0 && mem.is_mapped(out_addr, 8) {
                    let _ = mem.write_u64(out_addr, kernel.audio.blocks_mixed);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioOutGetSoundAvailability => {
            // cellAudioOutGetSoundAvailability(u32 audioOut, u32 type, u32 fs, u32 option)
            // type 0 = LPCM -> return 2 channels available for stereo 48 kHz (0 = unsupported for AC3/DTS)
            let audio_out = args[0] as u32;
            let coding_type = args[1] as u32;
            let ch = if audio_out == 0 && coding_type == 0 { 2u64 } else { 0u64 };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ch;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioOutGetState => {
            // cellAudioOutGetState(u32 audioOut, u32 deviceIndex, CellAudioOutState* state)
            // CellAudioOutState (24 bytes): state(u8=0 ENABLED), encoder(u8=0 LPCM), pad(6),
            // downMixer(u32=0), soundMode { type(u8=0), channel(u8=2), fs(u8=0x04 48kHz), pad(1), layout(u32=1 2ch) }
            if let Ok(addr) = u32::try_from(args[2]) {
                if addr != 0 && mem.is_mapped(addr, 24) {
                    let mut st = [0u8; 24];
                    st[0] = 0; // CELL_AUDIO_OUT_OUTPUT_STATE_ENABLED
                    st[1] = 0; // CELL_AUDIO_OUT_CODING_TYPE_LPCM
                    // downMixer = 0 (bytes 8..12)
                    // soundMode at offset 12: type=0, channel=2, fs=0x04 (48kHz), layout=1 (2ch)
                    st[12] = 0;
                    st[13] = 2;
                    st[14] = 0x04;
                    st[19] = 1;
                    let _ = mem.write_bytes(addr, &st);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioOutGetConfiguration => {
            // cellAudioOutGetConfiguration(u32 audioOut, CellAudioOutConfiguration* config, CellAudioOutOption* option)
            // CellAudioOutConfiguration (8 bytes): channel(u8=2), encoder(u8=0), pad(2), downMixer(u32=0)
            if let Ok(addr) = u32::try_from(args[1]) {
                if addr != 0 && mem.is_mapped(addr, 8) {
                    let mut cfg = [0u8; 8];
                    cfg[0] = 2; // 2 channels
                    cfg[1] = 0; // LPCM
                    let _ = mem.write_bytes(addr, &cfg);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioOutConfigure => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellAudioOutGetDeviceInfo => {
            // cellAudioOutGetDeviceInfo(u32 audioOut, u32 deviceIndex, CellAudioOutDeviceInfo* info)
            // portType(u8=1 HDMI), availableModeCount(u8=1), state(u8=0 ENABLED), pad(1), latency(u32=0),
            // availableModes[0] at offset 8: { type(0), channel(2), fs(0x04), pad(0), layout(1) }
            if let Ok(addr) = u32::try_from(args[2]) {
                if addr != 0 && mem.is_mapped(addr, 24) {
                    let mut info = [0u8; 24];
                    info[0] = 1; // HDMI
                    info[1] = 1; // 1 available mode
                    info[2] = 0; // ENABLED
                    info[8] = 0; // LPCM
                    info[9] = 2; // 2 channels
                    info[10] = 0x04; // 48 kHz
                    info[15] = 1; // 2ch layout
                    let _ = mem.write_bytes(addr, &info);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSysutilGetSystemParamInt => {
            let ret = hle_sysutil_get_param_int(args[0] as u32, args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellSysmoduleInitialize
        | HleFunction::CellSysmoduleLoadModule
        | HleFunction::CellSysmoduleUnloadModule
        | HleFunction::CellSysmoduleIsLoaded => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysPpuThreadGetId => {
            let ret = if let Ok(out_addr) = u32::try_from(args[0]) {
                if out_addr != 0 && mem.write_u64(out_addr, tid).is_ok() {
                    CELL_OK
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_EFAULT
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::SysLwmutexCreate
        | HleFunction::SysLwmutexDestroy
        | HleFunction::SysMmapperUnmapMemory
        | HleFunction::SysMmapperFreeMemory
        | HleFunction::SysInitializeTls => {
            if matches!(func, HleFunction::SysLwmutexDestroy) {
                kernel.lwmutex_owners.remove(&(args[0] as u32));
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysLwmutexLock => {
            let addr = args[0] as u32;
            match kernel.lwmutex_owners.get_mut(&addr) {
                None => {
                    kernel.lwmutex_owners.insert(addr, (tid, 1));
                    kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                }
                Some((owner, count)) if *owner == tid => {
                    *count = count.saturating_add(1);
                    kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                }
                Some(_) => {
                    kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
                    kernel.threads.block_current(WaitReason::LwMutex(addr));
                }
            }
            SyscallOutcome::Continue
        }
        HleFunction::SysLwmutexUnlock => {
            let addr = args[0] as u32;
            let mut released = false;
            if let Some((owner, count)) = kernel.lwmutex_owners.get_mut(&addr) {
                if *owner == tid {
                    if *count > 1 {
                        *count -= 1;
                    } else {
                        kernel.lwmutex_owners.remove(&addr);
                        released = true;
                    }
                }
            }
            if released {
                let waiter = kernel
                    .threads
                    .threads
                    .iter()
                    .find(|(_, t)| t.status == ThreadStatus::Blocked(WaitReason::LwMutex(addr)))
                    .map(|(&id, _)| id);
                if let Some(w_tid) = waiter {
                    kernel.lwmutex_owners.insert(addr, (w_tid, 1));
                    kernel.threads.wake(w_tid);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysMmapperAllocateMemory => {
            // (size, flags, *alloc_id) -> delegate to shm allocator with [0, size, flags, *alloc_id]
            let shm_args = [0, args[0], args[1], args[2], 0, 0];
            let ret = sys_mmapper_allocate_shared_memory(kernel, shm_args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::SysMmapperMapMemory => {
            let ret = sys_mmapper_map_shared_memory(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::SysTimeGetSystemTime => {
            static EPOCH_T0: std::sync::OnceLock<(std::time::Instant, u64)> =
                std::sync::OnceLock::new();
            let (t0, base_us) = *EPOCH_T0.get_or_init(|| {
                let us = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_micros() as u64;
                (std::time::Instant::now(), us)
            });
            let us = base_us.wrapping_add(t0.elapsed().as_micros() as u64);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = us;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmAddressToOffset => {
            let ret = hle_gcm_address_to_offset(kernel, args[0], args[1], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmInitDefaultFifoMode | HleFunction::CellGcmMapEaIoAddress => {
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmGetLabelAddress => {
            const GCM_LABELS_ADDR: u32 = 0x2F91_0000;
            if !mem.is_mapped(GCM_LABELS_ADDR, PAGE_SIZE) {
                let _ = mem.map_region(GCM_LABELS_ADDR, PAGE_SIZE);
            }
            let idx = (args[0] as u32) & 0xFF;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] =
                u64::from(GCM_LABELS_ADDR + idx * 16);
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmGetControlRegister => {
            const GCM_CTRL_ADDR: u32 = 0x2F92_0000;
            if !mem.is_mapped(GCM_CTRL_ADDR, PAGE_SIZE) {
                let _ = mem.map_region(GCM_CTRL_ADDR, PAGE_SIZE);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = u64::from(GCM_CTRL_ADDR);
            SyscallOutcome::Continue
        }
        HleFunction::CellVideoOutGetState => {
            // (videoOut, deviceIndex, CellVideoOutState* state)
            let ret = if let Ok(addr) = u32::try_from(args[2]) {
                if addr != 0 && mem.is_mapped(addr, 16) {
                    let mut buf = [0u8; 16];
                    buf[0] = 0; // CELL_VIDEO_OUT_OUTPUT_STATE_ENABLED
                    buf[1] = 1; // CELL_VIDEO_OUT_COLOR_SPACE_RGB
                    buf[8] = 2; // CELL_VIDEO_OUT_RESOLUTION_720
                    buf[9] = 0; // PROGRESSIVE
                    buf[10] = 0; // CONVERSION_NONE
                    buf[11] = 2; // ASPECT_16_9
                    buf[14..16].copy_from_slice(&1u16.to_be_bytes()); // 59.94Hz
                    if mem.write_bytes(addr, &buf).is_ok() {
                        CELL_OK
                    } else {
                        CELL_EFAULT
                    }
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_EFAULT
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellVideoOutGetResolution => {
            // (resolutionId, CellVideoOutResolution* resolution)
            let (w, h): (u16, u16) = match args[0] as u32 {
                1 => (1920, 1080),
                2 => (1280, 720),
                4 => (720, 480),
                5 => (720, 576),
                _ => (1280, 720),
            };
            let ret = if let Ok(addr) = u32::try_from(args[1]) {
                if addr != 0 && mem.is_mapped(addr, 4) {
                    let mut buf = [0u8; 4];
                    buf[0..2].copy_from_slice(&w.to_be_bytes());
                    buf[2..4].copy_from_slice(&h.to_be_bytes());
                    if mem.write_bytes(addr, &buf).is_ok() {
                        CELL_OK
                    } else {
                        CELL_EFAULT
                    }
                } else {
                    CELL_EFAULT
                }
            } else {
                CELL_EFAULT
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::SysPpuThreadCreate => {
            let ret = sys_ppu_thread_create(kernel, args, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGameBootCheck => {
            // (u32* type, u32* attributes, CellGameContentSize* size, char* dirName)
            if let Ok(type_ptr) = u32::try_from(args[0]) {
                if type_ptr != 0 && mem.is_mapped(type_ptr, 4) {
                    let _ = mem.write_u32(type_ptr, 1); // CELL_GAME_GAMETYPE_DISC
                }
            }
            if let Ok(attr_ptr) = u32::try_from(args[1]) {
                if attr_ptr != 0 && mem.is_mapped(attr_ptr, 4) {
                    let _ = mem.write_u32(attr_ptr, 0);
                }
            }
            if let Ok(size_ptr) = u32::try_from(args[2]) {
                if size_ptr != 0 && mem.is_mapped(size_ptr, 12) {
                    let _ = mem.write_u32(size_ptr, 20_000_000); // hddFreeSizeKB = 20 GB
                    let _ = mem.write_u32(size_ptr + 4, 0); // sizeKB
                    let _ = mem.write_u32(size_ptr + 8, 35); // sysSizeKB
                }
            }
            if let Ok(dir_ptr) = u32::try_from(args[3]) {
                if dir_ptr != 0 && mem.is_mapped(dir_ptr, 16) {
                    let _ = mem.write_bytes(dir_ptr, b"BLES01863\0");
                }
            }
            kernel.last_game_data_dir = None;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGameDataCheck => {
            // (u32 type, const char* dirName, CellGameContentSize* size)
            let gtype = args[0] as u32;
            let dir_name = read_guest_cstring(mem, args[1], 64).unwrap_or_default();
            if (gtype == 2 || gtype == 3) && !dir_name.is_empty() {
                kernel.last_game_data_dir = Some(dir_name);
            } else {
                kernel.last_game_data_dir = None;
            }
            if let Ok(size_ptr) = u32::try_from(args[2]) {
                if size_ptr != 0 && mem.is_mapped(size_ptr, 12) {
                    let _ = mem.write_u32(size_ptr, 20_000_000); // hddFreeSizeKB = 20 GB
                    let _ = mem.write_u32(size_ptr + 4, 0); // sizeKB
                    let _ = mem.write_u32(size_ptr + 8, 35); // sysSizeKB
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellUserInfoGetList => {
            // (u32* listNum, CellUserInfoUserList* listBuf, u32* currentUserId)
            if let Ok(num_ptr) = u32::try_from(args[0]) {
                if num_ptr != 0 && mem.is_mapped(num_ptr, 4) {
                    let _ = mem.write_u32(num_ptr, 1);
                }
            }
            if let Ok(list_ptr) = u32::try_from(args[1]) {
                if list_ptr != 0 && mem.is_mapped(list_ptr, 4) {
                    let _ = mem.write_u32(list_ptr, 1);
                }
            }
            if let Ok(cur_ptr) = u32::try_from(args[2]) {
                if cur_ptr != 0 && mem.is_mapped(cur_ptr, 4) {
                    let _ = mem.write_u32(cur_ptr, 1);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellUserInfoGetStat => {
            // (u32 id, CellUserInfoUserStat* stat): +0x00 u32 id, +0x04 char name[64]
            if let Ok(stat_ptr) = u32::try_from(args[1]) {
                if stat_ptr != 0 && mem.is_mapped(stat_ptr, 68) {
                    let _ = mem.write_u32(stat_ptr, args[0] as u32);
                    let _ = mem.write_bytes(stat_ptr + 4, &[0u8; 64]);
                    let _ = mem.write_bytes(stat_ptr + 4, b"CellForge\0");
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsSdataOpen => {
            // Try decrypted sidecar (<path>.dec or <stem>.dat) first, then fall back to <path>
            let mut opened = None;
            if let Ok(path) = read_guest_cstring(mem, args[0], 512) {
                let base_name = path.rsplit('/').next().unwrap_or("");
                let candidates = [
                    format!("{path}.unedat"),
                    format!("{path}.dec"),
                    if !base_name.is_empty() {
                        format!("/dev_bdvd/PS3_GAME/USRDIR/{base_name}.unedat")
                    } else {
                        String::new()
                    },
                    path.strip_suffix(".sdat")
                        .map(|s| format!("{s}.dat"))
                        .unwrap_or_default(),
                    path.clone(),
                ];
                for cand in candidates.iter().filter(|s| !s.is_empty()) {
                    if let Ok(fd) = kernel.vfs.open(cand, args[1] as u32) {
                        eprintln!("[CELLFORGE] cellFsSdataOpen({path:?}) -> {cand:?} (fd={fd})");
                        if let Ok(fd_ptr) = u32::try_from(args[2]) {
                            if fd_ptr != 0 && mem.is_mapped(fd_ptr, 4) {
                                let _ = mem.write_u32(fd_ptr, fd);
                            }
                        }
                        if kernel.opened_files.len() >= 128 {
                            kernel.opened_files.pop();
                        }
                        kernel.opened_files.push((cand.clone(), true));
                        opened = Some(CELL_OK);
                        break;
                    }
                }
            }
            let ret = opened.unwrap_or_else(|| sys_fs_open(kernel, args, mem));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellMsgDialogOpenErrorCode => {
            eprintln!("[CELLFORGE] cellMsgDialogOpenErrorCode(0x{:08X})", args[0] as u32);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsGetFreeSize => {
            // (const char* path, u32* block_size, u64* block_count)
            if let Ok(bs_ptr) = u32::try_from(args[1]) {
                if bs_ptr != 0 && mem.is_mapped(bs_ptr, 4) {
                    let _ = mem.write_u32(bs_ptr, 4096);
                }
            }
            if let Ok(bc_ptr) = u32::try_from(args[2]) {
                if bc_ptr != 0 && mem.is_mapped(bc_ptr, 8) {
                    let _ = mem.write_u64(bc_ptr, 5_000_000); // ~20 GB free
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursTaskGetContextSaveAreaSize => {
            // (u32* size, const CellSpursTaskLsPattern* lsPattern)
            if let Ok(sz_ptr) = u32::try_from(args[0]) {
                if sz_ptr != 0 && mem.is_mapped(sz_ptr, 4) {
                    let _ = mem.write_u32(sz_ptr, 0x4_0000); // 256 KiB full LS save area
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursWorkloadAttributeInitialize => {
            // _cellSpursWorkloadAttributeInitialize(attr, rev, sdk, pm, size, data, priority, minCont, maxCont)
            let attr = args[0] as u32;
            let pm = args[3] as u32;
            let size = args[4] as u32;
            let data = args[5];
            kernel
                .spurs_workload_attrs
                .insert(attr, (pm, size, data, String::new()));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursWorkloadAttributeSetName => {
            let attr = args[0] as u32;
            let cls = read_guest_cstring(mem, args[1], 64).unwrap_or_default();
            let inst = read_guest_cstring(mem, args[2], 64).unwrap_or_default();
            if let Some(entry) = kernel.spurs_workload_attrs.get_mut(&attr) {
                entry.3 = format!("{cls}/{inst}");
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursAddWorkloadWithAttribute => {
            // (spurs, *wid, attr)
            let spurs = args[0] as u32;
            let wid_out = args[1] as u32;
            let attr = args[2] as u32;
            let wid = kernel.next_workload_id & 15;
            kernel.next_workload_id = kernel.next_workload_id.wrapping_add(1);
            if wid_out != 0 && mem.is_mapped(wid_out, 4) {
                let _ = mem.write_u32(wid_out, wid);
            }
            if let Some(info) = kernel.spurs_workload_attrs.get(&attr).cloned() {
                eprintln!(
                    "[SPURS-WL] add wid={wid} name={:?} pm=0x{:08X} size=0x{:X} data=0x{:X}",
                    info.3, info.0, info.1, info.2
                );
                kernel.spurs_workloads.insert((spurs, wid), info);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursReadyCountStore => {
            // (spurs, wid, value)
            let spurs = args[0] as u32;
            let wid = args[1] as u32;
            let val = args[2] as u32;
            if spurs != 0 && wid < 16 && mem.is_mapped(spurs.wrapping_add(0x10 + wid), 1) {
                let _ = mem.write_u8(spurs.wrapping_add(0x10 + wid), val as u8);
            }
            if val > 0 {
                if let Some((pm, size, data, name)) =
                    kernel.spurs_workloads.get(&(spurs, wid)).cloned()
                {
                    run_spurs_workload(spurs, wid, val, pm, size, data, &name, mem);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsMkdir => {
            let ret = match read_guest_cstring(mem, args[0], 512) {
                Ok(path) => match kernel.vfs.resolve(&path) {
                    Ok(host) => match std::fs::create_dir_all(&host) {
                        Ok(()) => CELL_OK,
                        Err(_) => 0x8001_000D, // CELL_FS_EACCES
                    },
                    Err(e) => e,
                },
                Err(e) => e,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsUnlink => {
            let ret = match read_guest_cstring(mem, args[0], 512) {
                Ok(path) if path.starts_with("/dev_bdvd/") || path == "/dev_bdvd" => 0x8001_000D,
                Ok(path) => match kernel.vfs.resolve(&path) {
                    Ok(host) => {
                        let _ = std::fs::remove_file(&host);
                        CELL_OK
                    }
                    Err(e) => e,
                },
                Err(e) => e,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsAllocateFileAreaWithoutZeroFill => {
            // (const char* path, uint64_t size)
            let size = args[1];
            let ret = match read_guest_cstring(mem, args[0], 512) {
                Ok(path) if path.starts_with("/dev_bdvd/") || path == "/dev_bdvd" => 0x8001_000D,
                Ok(path) => match kernel.vfs.resolve(&path) {
                    Ok(host) => {
                        eprintln!("[CELLFORGE] cellFsAllocateFileAreaWithoutZeroFill({path:?}, {size})");
                        if let Some(parent) = host.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        match std::fs::OpenOptions::new()
                            .create(true)
                            .write(true)
                            .open(&host)
                            .and_then(|f| f.set_len(size))
                        {
                            Ok(()) => CELL_OK,
                            Err(_) => 0x8001_000D,
                        }
                    }
                    Err(e) => e,
                },
                Err(e) => e,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGameContentPermit => {
            // (char* contentInfoPath, char* usrdirPath)
            let (info_path, usrdir_path) = if let Some(dir) = kernel.last_game_data_dir.take() {
                let info = format!("/dev_hdd0/game/{dir}");
                let usr = format!("/dev_hdd0/game/{dir}/USRDIR");
                if let Ok(host) = kernel.vfs.resolve(&usr) {
                    let _ = std::fs::create_dir_all(&host);
                }
                (info, usr)
            } else {
                (
                    "/dev_bdvd/PS3_GAME".to_owned(),
                    "/dev_bdvd/PS3_GAME/USRDIR".to_owned(),
                )
            };
            if let Ok(info_ptr) = u32::try_from(args[0]) {
                let mut bytes = info_path.into_bytes();
                bytes.push(0);
                if info_ptr != 0 && mem.is_mapped(info_ptr, bytes.len() as u32) {
                    let _ = mem.write_bytes(info_ptr, &bytes);
                }
            }
            if let Ok(usr_ptr) = u32::try_from(args[1]) {
                let mut bytes = usrdir_path.into_bytes();
                bytes.push(0);
                if usr_ptr != 0 && mem.is_mapped(usr_ptr, bytes.len() as u32) {
                    let _ = mem.write_bytes(usr_ptr, &bytes);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmSetFlipCommand => {
            // _cellGcmSetFlipCommand(CellGcmContextData* ctx, uint8_t id)
            // Sync ctrl->put with ctx->current before draining so commands written after a
            // mid-frame FIFO wrap (CellGcmDefaultCallback) are never split across two flips.
            if let Ok(ctx_addr) = u32::try_from(args[0]) {
                if ctx_addr != 0 && mem.is_mapped(ctx_addr, 12) {
                    if let Ok(current) = mem.read_u32(ctx_addr + 8) {
                        let io_base = kernel.gcm_io_address;
                        if io_base != 0 && current >= io_base {
                            let cur_off = current.wrapping_sub(io_base);
                            if cur_off < kernel.gcm_io_size && mem.is_mapped(GCM_CTRL_ADDR, 12) {
                                let _ = mem.write_u32(GCM_CTRL_ADDR, cur_off);
                            }
                        }
                    }
                }
            }
            drain_gcm_fifo(kernel, mem);
            let buf_id = u32::from(args[1] as u8);
            let _ = kernel.rsx.flip(mem, buf_id);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            // Invoke registered cellGcmSetFlipHandler(head=0) callback if set
            if kernel.gcm_flip_handler_opd != 0 && mem.is_mapped(kernel.gcm_flip_handler_opd, 8) {
                let opd_pc = mem.read_u32(kernel.gcm_flip_handler_opd).unwrap_or(0);
                let opd_toc = mem.read_u32(kernel.gcm_flip_handler_opd + 4).unwrap_or(0);
                let ret_stub = kernel
                    .hle
                    .lookup_stub_addr("cellGcmSys", 0xFFFF_0003)
                    .unwrap_or(0);
                if opd_pc != 0 && ret_stub != 0 {
                    if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                        kernel
                            .flip_handler_ret
                            .insert(tid, (t.state.lr, t.state.gpr[2]));
                        t.state.gpr[3] = 0; // head = 0
                        t.state.gpr[2] = u64::from(opd_toc);
                        t.state.lr = u64::from(ret_stub);
                        t.state.pc = u64::from(opd_pc);
                    }
                    return SyscallOutcome::Continue;
                }
            }
            // 60 Hz VSync pacing: yield/sleep ~1M steps between flips when other threads are actively loading
            let has_other_ready = kernel
                .threads
                .threads
                .iter()
                .any(|(&other_tid, t)| other_tid != tid && t.status == ThreadStatus::Ready);
            if has_other_ready {
                kernel.threads.block_current(WaitReason::LwCondTimed {
                    addr: 0xFFFF_FFFF,
                    wake_step: kernel.current_step.saturating_add(1_000_000),
                });
            }
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmSetFlipHandler => {
            kernel.gcm_flip_handler_opd = args[0] as u32;
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmFlipHandlerReturn => {
            if let Some((orig_lr, orig_r2)) = kernel.flip_handler_ret.remove(&tid) {
                if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                    t.state.lr = orig_lr;
                    t.state.gpr[2] = orig_r2;
                    t.state.gpr[3] = CELL_OK;
                }
            }
            let has_other_ready = kernel
                .threads
                .threads
                .iter()
                .any(|(&other_tid, t)| other_tid != tid && t.status == ThreadStatus::Ready);
            if has_other_ready {
                kernel.threads.block_current(WaitReason::LwCondTimed {
                    addr: 0xFFFF_FFFF,
                    wake_step: kernel.current_step.saturating_add(1_000_000),
                });
            }
            SyscallOutcome::Continue
        }
        HleFunction::SysLwcondWait => {
            let lwcond_addr = args[0] as u32;
            let timeout = args[1];
            // Release the associated sys_lwmutex_t (stored at lwcond_addr + 0) while waiting
            let assoc_mtx = mem.read_u32(lwcond_addr).unwrap_or(0);
            if assoc_mtx != 0 {
                if let Some(&(owner, _)) = kernel.lwmutex_owners.get(&assoc_mtx) {
                    if owner == tid {
                        kernel.lwmutex_owners.remove(&assoc_mtx);
                        let waiter = kernel
                            .threads
                            .threads
                            .iter()
                            .find(|(_, t)| {
                                t.status == ThreadStatus::Blocked(WaitReason::LwMutex(assoc_mtx))
                            })
                            .map(|(&id, _)| id);
                        if let Some(w_tid) = waiter {
                            kernel.lwmutex_owners.insert(assoc_mtx, (w_tid, 1));
                            kernel.threads.wake(w_tid);
                        }
                    }
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            let has_other_ready = kernel
                .threads
                .threads
                .iter()
                .any(|(&other_tid, t)| {
                    other_tid != tid
                        && matches!(
                            t.status,
                            ThreadStatus::Ready | ThreadStatus::Blocked(WaitReason::LwCondTimed { .. })
                        )
                });
            if has_other_ready {
                if timeout == 0 {
                    kernel.threads.block_current(WaitReason::LwCond(lwcond_addr));
                } else {
                    // Sleep ~2M PPU steps per timed wait (or until signaled) so idle worker threads don't starve main thread
                    let wait_steps = timeout.clamp(10_000, 2_000_000);
                    kernel.threads.block_current(WaitReason::LwCondTimed {
                        addr: lwcond_addr,
                        wake_step: kernel.current_step.saturating_add(wait_steps),
                    });
                }
            } else {
                kernel.threads.yield_current();
            }
            SyscallOutcome::Continue
        }
        HleFunction::SysLwcondCreate => {
            if let Ok(lwcond_addr) = u32::try_from(args[0]) {
                if lwcond_addr != 0 && mem.is_mapped(lwcond_addr, 4) {
                    let _ = mem.write_u32(lwcond_addr, args[1] as u32);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysLwcondSignal => {
            let lwcond_addr = args[0] as u32;
            let waiter = kernel
                .threads
                .threads
                .iter()
                .find(|(_, t)| {
                    matches!(
                        t.status,
                        ThreadStatus::Blocked(WaitReason::LwCond(a))
                            | ThreadStatus::Blocked(WaitReason::LwCondTimed { addr: a, .. })
                            if a == lwcond_addr
                    )
                })
                .map(|(&id, _)| id);
            if let Some(w_tid) = waiter {
                if let Some(t) = kernel.threads.threads.get_mut(&w_tid) {
                    t.state.gpr[3] = CELL_OK;
                }
                kernel.threads.wake(w_tid);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysLwcondSignalAll => {
            let lwcond_addr = args[0] as u32;
            let waiters: Vec<u64> = kernel
                .threads
                .threads
                .iter()
                .filter(|(_, t)| {
                    matches!(
                        t.status,
                        ThreadStatus::Blocked(WaitReason::LwCond(a))
                            | ThreadStatus::Blocked(WaitReason::LwCondTimed { addr: a, .. })
                            if a == lwcond_addr
                    )
                })
                .map(|(&id, _)| id)
                .collect();
            for w_tid in waiters {
                if let Some(t) = kernel.threads.threads.get_mut(&w_tid) {
                    t.state.gpr[3] = CELL_OK;
                }
                kernel.threads.wake(w_tid);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGameGetParamString => {
            // (id, char* buf, u32 bufsize)
            let s: &[u8] = match args[0] as u32 {
                100 => b"BLES01863\0",      // CELL_GAME_PARAMID_TITLE_ID
                101 => b"Rayman Legends\0", // CELL_GAME_PARAMID_TITLE
                106 => b"01.00\0",          // CELL_GAME_PARAMID_APP_VER
                _ => b"\0",
            };
            let max_len = (args[2] as usize).min(s.len());
            if let Ok(dst) = u32::try_from(args[1]) {
                if dst != 0 && max_len > 0 && mem.is_mapped(dst, max_len as u32) {
                    let _ = mem.write_bytes(dst, &s[..max_len]);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGameGetParamInt => {
            if let Ok(dst) = u32::try_from(args[1]) {
                if dst != 0 && mem.is_mapped(dst, 4) {
                    let _ = mem.write_u32(dst, 0);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::SysProcessIsStack => {
            let addr = args[0] as u32;
            let is_stack = u64::from(addr >= 0xD000_0000);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = is_stack;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursLFQueuePushBody => {
            // Sony EdgeZlibInflateQElement / SPU VRAM DMA copy element (32 bytes BE):
            // [0] src_ea, [1] dst_ea, [2] src_len, [3] dst_len
            let buf = args[1] as u32;
            if buf != 0 && mem.is_mapped(buf, 32) {
                let src_ea = mem.read_u32(buf).unwrap_or(0);
                let dst_ea = mem.read_u32(buf + 4).unwrap_or(0);
                let src_len = mem.read_u32(buf + 8).unwrap_or(0);
                let dst_len = mem.read_u32(buf + 12).unwrap_or(0);
                if src_ea != 0
                    && dst_ea != 0
                    && src_len > 0
                    && dst_len > 0
                    && dst_len <= 64 * 1024 * 1024
                    && mem.is_mapped(src_ea, src_len)
                    && mem.is_mapped(dst_ea, dst_len)
                {
                    let mut src_data = vec![0u8; src_len as usize];
                    if mem.read_bytes(src_ea, &mut src_data).is_ok() {
                        // Direct raw DMA copy (e.g. UbiArt SPU 64KB chunk upload to RSX VRAM 0xC000_0000+)
                        if src_len == dst_len && dst_ea >= 0xC000_0000 {
                            let _ = mem.write_bytes(dst_ea, &src_data);
                        } else {
                            use std::io::Read;
                            let mut out = Vec::with_capacity(dst_len as usize);
                            let _ = flate2::read::DeflateDecoder::new(&src_data[..])
                                .read_to_end(&mut out);
                            if out.is_empty() {
                                let _ = flate2::read::ZlibDecoder::new(&src_data[..])
                                    .read_to_end(&mut out);
                            }
                            if !out.is_empty() {
                                let write_len = out.len().min(dst_len as usize);
                                let _ = mem.write_bytes(dst_ea, &out[..write_len]);
                            } else if src_len == dst_len {
                                // Fallback: raw copy when uncompressed SPU copy element is pushed
                                let _ = mem.write_bytes(dst_ea, &src_data);
                            }
                        }
                    }
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmDefaultCallback => {
            // CellGcmContextCallback(CellGcmContextData* ctx, uint32_t count)
            // Flush ALL commands written up to ctx->current BEFORE resetting ring buffer to begin!
            // Without syncing put = ctx->current - io_base first, ~100 draw calls right before a
            // FIFO wrap were silently discarded, causing periodic 10-draw flickering frames.
            if let Ok(ctx_addr) = u32::try_from(args[0]) {
                if ctx_addr != 0 && mem.is_mapped(ctx_addr, 16) {
                    if let (Ok(begin), Ok(current)) =
                        (mem.read_u32(ctx_addr), mem.read_u32(ctx_addr + 8))
                    {
                        let io_base = kernel.gcm_io_address;
                        if io_base != 0 && current >= io_base {
                            let cur_off = current.wrapping_sub(io_base);
                            if cur_off < kernel.gcm_io_size && mem.is_mapped(GCM_CTRL_ADDR, 12) {
                                let _ = mem.write_u32(GCM_CTRL_ADDR, cur_off);
                            }
                        }
                        drain_gcm_fifo(kernel, mem);
                        let _ = mem.write_u32(ctx_addr + 8, begin); // current = begin
                    } else {
                        drain_gcm_fifo(kernel, mem);
                    }
                } else {
                    drain_gcm_fifo(kernel, mem);
                }
            } else {
                drain_gcm_fifo(kernel, mem);
            }
            if mem.is_mapped(GCM_CTRL_ADDR, 12) {
                let _ = mem.write_u32(GCM_CTRL_ADDR, 0); // put = 0
                let _ = mem.write_u32(GCM_CTRL_ADDR + 4, 0); // get = 0
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSailGetFrameEos => {
            // Return CELL_SAIL_ERROR_INVALID_STATE (0x80610703) so intro video cleanly ends and game enters Title Screen
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = 0x8061_0703;
            SyscallOutcome::Continue
        }
        HleFunction::CellSaveDataAutoLoad2 => {
            // (version, dirName, errDialog, setBuf, funcStat_opd, funcFile_opd, container, userdata)
            const SAVEDATA_SCRATCH: u32 = 0x2F93_0000;
            let func_stat_opd = args[4] as u32;
            let func_file_opd = args[5] as u32;
            let userdata = kernel.threads.threads[&tid].state.gpr[10] as u32;
            if func_stat_opd != 0 && mem.is_mapped(func_stat_opd, 8) {
                let opd_pc = mem.read_u32(func_stat_opd).unwrap_or(0);
                let opd_toc = mem.read_u32(func_stat_opd + 4).unwrap_or(0);
                let step_stub = kernel
                    .hle
                    .lookup_stub_addr("cellSysutil", 0xFFFF_0002)
                    .unwrap_or(0);
                if opd_pc != 0 && step_stub != 0 {
                    if !mem.is_mapped(SAVEDATA_SCRATCH, PAGE_SIZE) {
                        let _ = mem.map_region(SAVEDATA_SCRATCH, PAGE_SIZE);
                    }
                    let _ = mem.write_bytes(SAVEDATA_SCRATCH, &[0u8; 0x1400]);
                    // CellSaveDataCBResult @ +0x0000: result(i32)=0, progressBarInc(u32)=0, errNeedSizeKB(i32)=0, invalidMsg(u32)=0, userdata(u32)
                    let _ = mem.write_u32(SAVEDATA_SCRATCH + 16, userdata);
                    // CellSaveDataStatGet @ +0x0100 (size ~0x670 bytes):
                    // +0x00: hddFreeSizeKB, +0x04: isNewData, +0x08: dirName[32], +0x650: sysSizeKB
                    let stat_get = SAVEDATA_SCRATCH + 0x0100;
                    let _ = mem.write_u32(stat_get, 10_000_000);
                    let _ = mem.write_u32(stat_get + 4, 1); // isNewData = TRUE
                    if let Ok(dir_name) = read_guest_cstring(mem, args[1], 31) {
                        let _ = mem.write_bytes(stat_get + 8, dir_name.as_bytes());
                    }
                    let _ = mem.write_u32(stat_get + 0x650, 35); // sysSizeKB
                    let stat_set = SAVEDATA_SCRATCH + 0x0900;
                    if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                        kernel.savedata_active.insert(
                            tid,
                            crate::SaveDataCallState {
                                orig_lr: t.state.lr,
                                orig_r2: t.state.gpr[2],
                                func_file_opd,
                                scratch: SAVEDATA_SCRATCH,
                                file_steps: 0,
                            },
                        );
                        t.state.gpr[3] = u64::from(SAVEDATA_SCRATCH);
                        t.state.gpr[4] = u64::from(stat_get);
                        t.state.gpr[5] = u64::from(stat_set);
                        t.state.gpr[2] = u64::from(opd_toc);
                        t.state.lr = u64::from(step_stub);
                        t.state.pc = u64::from(opd_pc);
                    }
                    return SyscallOutcome::Continue;
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSaveDataStep => {
            if let Some(mut st) = kernel.savedata_active.remove(&tid) {
                let cb_res = mem.read_u32(st.scratch).unwrap_or(1) as i32;
                let file_get = st.scratch + 0x1100;
                let file_set = st.scratch + 0x1200;
                if cb_res == 0
                    && st.func_file_opd != 0
                    && st.file_steps < 16
                    && mem.is_mapped(st.func_file_opd, 8)
                {
                    let opd_pc = mem.read_u32(st.func_file_opd).unwrap_or(0);
                    let opd_toc = mem.read_u32(st.func_file_opd + 4).unwrap_or(0);
                    let step_stub = kernel
                        .hle
                        .lookup_stub_addr("cellSysutil", 0xFFFF_0002)
                        .unwrap_or(0);
                    if opd_pc != 0 && step_stub != 0 {
                        if st.file_steps > 0 {
                            // CellSaveDataFileSet (32-bit PS3): +0x18 fileSize, +0x1C fileBufSize
                            let fsz = mem.read_u32(file_set + 0x18).unwrap_or(0);
                            let bsz = mem.read_u32(file_set + 0x1C).unwrap_or(0);
                            let req_size = if fsz != 0 { fsz } else { bsz };
                            let _ = mem.write_u32(file_get, req_size); // excSize
                        } else {
                            let _ = mem.write_u32(file_get, 0);
                        }
                        let _ = mem.write_bytes(file_set, &[0u8; 64]);
                        let scratch = st.scratch;
                        st.file_steps += 1;
                        kernel.savedata_active.insert(tid, st);
                        if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                            t.state.gpr[3] = u64::from(scratch);
                            t.state.gpr[4] = u64::from(file_get);
                            t.state.gpr[5] = u64::from(file_set);
                            t.state.gpr[2] = u64::from(opd_toc);
                            t.state.lr = u64::from(step_stub);
                            t.state.pc = u64::from(opd_pc);
                        }
                        return SyscallOutcome::Continue;
                    }
                }
                if let Some(t) = kernel.threads.threads.get_mut(&tid) {
                    t.state.gpr[2] = st.orig_r2;
                    t.state.gpr[3] = if cb_res < 0 { 0x8002_B401 } else { CELL_OK };
                    t.state.lr = st.orig_lr;
                }
                return SyscallOutcome::Continue;
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsReaddir => {
            // cellFsReaddir(int fd, CellFsDirent* dir, uint64_t* nread)
            if let Ok(nread_ptr) = u32::try_from(args[2]) {
                if nread_ptr != 0 && mem.is_mapped(nread_ptr, 8) {
                    let _ = mem.write_u64(nread_ptr, 0);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellFsFstat => {
            let ret = match kernel.vfs.fstat(args[0] as u32) {
                Ok((mode, size)) => write_cell_fs_stat(mem, args[1], mode, size),
                Err(code) => code,
            };
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmGetTiledPitchSize => {
            const TILED_PITCHES: &[u32] = &[
                0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800, 0xA00, 0xC00, 0xD00, 0xE00,
                0x1000, 0x1400, 0x1800, 0x1A00, 0x1C00, 0x2000, 0x2800, 0x3000, 0x3400, 0x3800,
                0x4000, 0x5000, 0x6000, 0x6800, 0x7000, 0x8000, 0xA000, 0xC000, 0xD000, 0xE000,
                0x10000,
            ];
            let req = args[0] as u32;
            let pitch = TILED_PITCHES
                .iter()
                .copied()
                .find(|&p| p >= req)
                .unwrap_or(0);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = u64::from(pitch);
            SyscallOutcome::Continue
        }
        HleFunction::CellGcmMapMainMemory => {
            // (const void* ea, uint32_t size, uint32_t* offset)
            let ret = hle_gcm_address_to_offset(kernel, args[0], args[2], mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = ret;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursJobChainAttributeInitialize => {
            // _cellSpursJobChainAttributeInitialize(revision, sdkVersion, attr, jobList, sizeJob, maxGrabbedJob, ...)
            let attr = args[2] as u32;
            let job_list = args[3] as u32;
            kernel
                .spurs_jobchain_attrs
                .insert(attr, (job_list, String::new()));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursJobChainAttributeSetName => {
            let attr = args[0] as u32;
            let name = read_guest_cstring(mem, args[1], 64).unwrap_or_default();
            if let Some(entry) = kernel.spurs_jobchain_attrs.get_mut(&attr) {
                entry.1 = name;
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursCreateJobChainWithAttribute => {
            let jc = args[1] as u32;
            let attr = args[2] as u32;
            let info = kernel
                .spurs_jobchain_attrs
                .get(&attr)
                .cloned()
                .unwrap_or((0, String::new()));
            kernel.spurs_jobchains.insert(jc, (info.0, info.1, false));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursRunJobChain => {
            // cellSpursRunJobChain(CellSpursJobChain* jobChain)
            let jc = args[0] as u32;
            if let Some(entry) = kernel.spurs_jobchains.get_mut(&jc) {
                entry.2 = true;
            }
            poll_spurs_jobchains(kernel, mem);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursTasksetAttributeInitialize => {
            // _cellSpursTasksetAttributeInitialize(attr, revision, sdkVersion, args, priority, maxContention)
            let attr = args[0] as u32;
            let ts_args = args[3];
            kernel.spurs_taskset_attrs.insert(attr, ts_args);
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursCreateTaskset => {
            // cellSpursCreateTaskset(spurs, taskset, args, priority, maxContention)
            let taskset = args[1] as u32;
            let ts_args = args[2];
            kernel.spurs_tasksets.insert(taskset, (ts_args, 0));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursCreateTasksetWithAttribute => {
            // cellSpursCreateTasksetWithAttribute(spurs, taskset, attr)
            let taskset = args[1] as u32;
            let attr = args[2] as u32;
            let ts_args = kernel.spurs_taskset_attrs.get(&attr).copied().unwrap_or(0);
            kernel.spurs_tasksets.insert(taskset, (ts_args, 0));
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursCreateTask => {
            // cellSpursCreateTask(taskset, *idTask, eaElf, eaContext, sizeContext, lsPattern, argument)
            let taskset = args[0] as u32;
            let id_out = args[1] as u32;
            let elf_ea = args[2] as u32;
            let arg_ptr = kernel.threads.threads[&tid].state.gpr[9] as u32;
            let (ts_args, task_id) = {
                let entry = kernel.spurs_tasksets.entry(taskset).or_insert((0, 0));
                let id = entry.1;
                entry.1 += 1;
                (entry.0, id)
            };
            if id_out != 0 && mem.is_mapped(id_out, 4) {
                let _ = mem.write_u32(id_out, task_id);
            }
            if let Some(mut task) = load_spurs_task(mem, taskset, task_id, elf_ea, ts_args, arg_ptr) {
                if let Some(arc_mem) = kernel.spurs_async_mem.as_ref().cloned() {
                    if let Some(spu_box) = task.spu.take() {
                        task.async_worker = Some(spawn_spurs_async_worker(spu_box, arc_mem, task_id));
                    }
                }
                kernel.spurs_tasks.insert((taskset, task_id), task);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursSendSignal => {
            // _cellSpursSendSignal(taskset, idTask)
            let taskset = args[0] as u32;
            let task_id = args[1] as u32;
            let mut dispatched_async = false;
            if let Some(task) = kernel.spurs_tasks.get_mut(&(taskset, task_id)) {
                if let Some(worker) = &task.async_worker {
                    let mut ctrl = worker.ctrl.0.lock().unwrap();
                    // Ensure the previous 512-sample pair finished before kicking the next one
                    // so PPU and SPU never race on MultiStream's shared command/status memory.
                    // With native x86-64 SPU JIT (~1-2ms << 10.67ms audio period), `busy` is false.
                    while (ctrl.busy || ctrl.pending_signals > 0) && !ctrl.shutdown {
                        ctrl = worker.ctrl.1.wait(ctrl).unwrap();
                    }
                    let is_first_init = ctrl.completed_pairs == 0;
                    ctrl.pending_signals = 1;
                    ctrl.busy = true;
                    worker.ctrl.1.notify_all();
                    // On the very first signal (~2.3ms), wait once so MultiStream PPU observes
                    // SPU initialization complete before enabling music/SFX voices.
                    if is_first_init {
                        while (ctrl.busy || ctrl.pending_signals > 0) && !ctrl.shutdown {
                            ctrl = worker.ctrl.1.wait(ctrl).unwrap();
                        }
                    }
                    dispatched_async = true;
                } else {
                    task.signaled = true;
                    task.waiting_signal = false;
                }
            }
            if !dispatched_async {
                step_spurs_audio_block(kernel, mem);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursEventFlagInitialize => {
            // _cellSpursEventFlagInitialize(spurs, flag, clearMode, direction)
            let flag = args[1] as u32;
            if flag != 0 && mem.is_mapped(flag, 16) {
                let _ = mem.write_bytes(flag, &[0u8; 16]);
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
        HleFunction::CellSpursEventFlagWait => {
            // cellSpursEventFlagWait(flag, *mask, mode)
            let flag = args[0] as u32;
            let mask_ptr = args[1] as u32;
            if !kernel.spurs_tasks.is_empty() {
                poll_spurs_tasks(kernel, mem);
            }
            if flag != 0 && mask_ptr != 0 && mem.is_mapped(flag, 4) && mem.is_mapped(mask_ptr, 2) {
                let cur = mem.read_u16(flag).unwrap_or(0);
                let wanted = mem.read_u16(mask_ptr).unwrap_or(0);
                let matched = cur & wanted;
                if matched != 0 {
                    let _ = mem.write_u16(mask_ptr, matched);
                    let _ = mem.write_u16(flag, cur & !matched);
                }
            }
            kernel.threads.threads.get_mut(&tid).unwrap().state.gpr[3] = CELL_OK;
            SyscallOutcome::Continue
        }
    }
}

fn run_spurs_spu_job(mem: &MemoryBus, job_ea: u32, jc: u32, flip: u64) {
    const JOB_BASE: u32 = 0x04000;
    const RET_ADDR: u32 = 0x03FF0;
    const JOB_DMA_TAG: u32 = 20;
    const JOB_STACK_DEFAULT: u32 = 8192;
    const MAX_SPU_STEPS: u32 = 1_000_000;

    let align1024 = |x: u32| (x + 1023) & !1023;
    let Ok(ea_bin_64) = mem.read_u64(job_ea) else { return };
    let ea_bin = (ea_bin_64 & !1) as u32;
    let size_bin = (mem.read_u16(job_ea + 0x08).unwrap_or(0) as u32) << 4;
    let n_dma = (mem.read_u16(job_ea + 0x0A).unwrap_or(0) as u32) / 8;
    let use_io = mem.read_u32(job_ea + 0x10).unwrap_or(0);
    let size_io = mem.read_u32(job_ea + 0x14).unwrap_or(0);
    let size_out = mem.read_u32(job_ea + 0x18).unwrap_or(0);
    let size_stk_raw = (mem.read_u16(job_ea + 0x1C).unwrap_or(0) as u32) << 4;
    let size_stk = if size_stk_raw == 0 { JOB_STACK_DEFAULT } else { size_stk_raw };
    let size_scr = (mem.read_u16(job_ea + 0x1E).unwrap_or(0) as u32) << 4;
    let n_cache = (mem.read_u32(job_ea + 0x24).unwrap_or(0) / 8).min(4);

    if ea_bin == 0 || size_bin == 0 || JOB_BASE.saturating_add(size_bin) > SPU_LS_SIZE as u32 {
        return;
    }
    if !mem.is_mapped(ea_bin, size_bin) {
        return;
    }

    thread_local! {
        static SPU_SCRATCH: std::cell::RefCell<(Box<SpuThreadState>, cellforge_spu::SpuJit, u32, u32, u32, Vec<u8>)> =
            std::cell::RefCell::new((Box::new(SpuThreadState::new(0)), cellforge_spu::SpuJit::new(), 0, 0, 0, Vec::new()));
    }
    let bin_w0 = mem.read_u32(ea_bin).unwrap_or(0);
    SPU_SCRATCH.with(|cell| {
    let mut guard = cell.borrow_mut();
    let (spu, spu_jit, last_ea, last_sz, last_w0, bin_cache) = &mut *guard;
    spu.ls[..0x400].fill(0);
    spu.gpr.fill([0; 4]);
    spu.stopped = false;
    spu.stop_code = 0;
    spu.mfc_lsa = 0;
    spu.mfc_eah = 0;
    spu.mfc_eal = 0;
    spu.mfc_size = 0;
    spu.mfc_tag_id = 0;
    spu.mfc_tag_mask = 0;
    spu.mfc_atomic_stat = 0;
    spu.in_mbox.clear();
    spu.out_mbox.clear();
    if *last_ea != ea_bin || *last_sz != size_bin || *last_w0 != bin_w0 {
        bin_cache.resize(size_bin as usize, 0);
        if mem.read_bytes(ea_bin, bin_cache).is_err() {
            *last_sz = 0;
            return;
        }
        let dirty_sz = (*last_sz).max(size_bin);
        spu.mark_ls_dma_dirty(JOB_BASE as usize, dirty_sz as usize);
        *last_ea = ea_bin;
        *last_sz = size_bin;
        *last_w0 = bin_w0;
    }
    spu.ls[JOB_BASE as usize..(JOB_BASE + size_bin) as usize].copy_from_slice(bin_cache);

    let mut p = align1024(JOB_BASE + size_bin);
    let io_ls = p;
    p += align1024(size_io);
    let mut out_ls = p;
    p += align1024(size_out);
    if use_io != 0 && size_out == 0 {
        out_ls = io_ls;
    }
    if size_io > 0 && io_ls.saturating_add(size_io) <= SPU_LS_SIZE as u32 {
        spu.ls[io_ls as usize..(io_ls + size_io) as usize].fill(0);
    }
    if size_out > 0 && out_ls.saturating_add(size_out) <= SPU_LS_SIZE as u32 {
        spu.ls[out_ls as usize..(out_ls + size_out) as usize].fill(0);
    }
    let ss_size = align1024(size_scr.saturating_add(size_stk));
    let s_ls = p;
    let stack_top = p.saturating_add(ss_size);
    p = stack_top;

    let dma_base = job_ea + 0x30;
    let cache_base = dma_base + n_dma * 8;
    let mut cache_ls = [0u32; 4];
    for i in 0..n_cache {
        let Ok(e) = mem.read_u64(cache_base + i * 8) else { continue };
        let sz = (e >> 32) as u32;
        let eal = e as u32;
        if sz == 0 || eal == 0 || p.saturating_add(sz) > SPU_LS_SIZE as u32 || !mem.is_mapped(eal, sz) {
            continue;
        }
        if mem.read_bytes(eal, &mut spu.ls[p as usize..(p + sz) as usize]).is_ok() {
            cache_ls[i as usize] = p;
            p += align1024(sz);
        }
    }

    let mut io_cur = io_ls;
    for i in 0..n_dma {
        let Ok(e) = mem.read_u64(dma_base + i * 8) else { continue };
        let sz = ((e >> 32) & 0x7FFF) as u32;
        let eal = e as u32;
        if sz == 0 || eal == 0 || io_cur.saturating_add(sz) > SPU_LS_SIZE as u32 || !mem.is_mapped(eal, sz) {
            continue;
        }
        if mem.read_bytes(eal, &mut spu.ls[io_cur as usize..(io_cur + sz) as usize]).is_ok() {
            io_cur += (sz + 15) & !15;
        }
    }

    let desc_ls = (SPU_LS_SIZE as u32) - 0x400;
    let ctx_ls = desc_ls - 0x40;
    let dsz = if mem.is_mapped(job_ea, 256) {
        256
    } else if mem.is_mapped(job_ea, 128) {
        128
    } else {
        64
    };
    let _ = mem.read_bytes(job_ea, &mut spu.ls[desc_ls as usize..(desc_ls + dsz) as usize]);

    spu.ls[ctx_ls as usize..(ctx_ls + 0x40) as usize].fill(0);
    // Kernel LS area (0x00000..0x03FFF): SPU number, DMA tag, stop trampoline
    spu.ls_write_u32(0x1C8, 0);
    spu.ls_write_u32(0x1CC, JOB_DMA_TAG);
    spu.ls_write_u32(RET_ADDR, 0x0000_0100); // stop 0x100

    let is_jobcrt = &spu.ls[(JOB_BASE + 0x30) as usize..(JOB_BASE + 0x36) as usize] == b"JOBCRT";
    let jm_iface = if is_jobcrt { ctx_ls + 0x30 } else { 0 };
    let size_field = ((if dsz == 64 { 0 } else { dsz / 128 }) & 0xF) << 28;
    spu.ls_write_u32(ctx_ls + 0x00, io_ls);
    for i in 0..4u32 {
        spu.ls_write_u32(ctx_ls + 0x04 + i * 4, cache_ls[i as usize]);
    }
    spu.ls_write_u32(ctx_ls + 0x14, size_field | jm_iface);
    spu.ls_write_u32(ctx_ls + 0x18, ((n_dma & 0xFFFF) << 16) | (n_cache & 0xFFFF));
    spu.ls_write_u32(ctx_ls + 0x1C, out_ls);
    spu.ls_write_u32(ctx_ls + 0x20, s_ls);
    spu.ls_write_u32(ctx_ls + 0x24, JOB_DMA_TAG);
    spu.ls_write_u32(ctx_ls + 0x28, 0);
    spu.ls_write_u32(ctx_ls + 0x2C, job_ea);

    let entry_off = if is_jobcrt {
        let off = spu.ls_read_u32(JOB_BASE + 0x1C);
        if off >= 0x40 && off < size_bin && (off & 3) == 0 {
            off
        } else {
            0
        }
    } else {
        0
    };

    let sp = (stack_top - 32) & !15;
    let stk_base = s_ls + size_scr;
    let avail = sp.saturating_sub(stk_base);
    spu.gpr[0] = [RET_ADDR, 0, 0, 0];
    spu.gpr[1] = [sp, avail, 0, 0];
    spu.gpr[3] = [ctx_ls, 0, 0, 0];
    spu.gpr[4] = [desc_ls, 0, 0, 0];
    spu.pc = JOB_BASE + entry_off;

    let (steps, reason, detail) = match spu_jit.run_batch(spu, mem, MAX_SPU_STEPS as usize, false) {
        Ok((ran, SpuStepOutcome::Continue)) => (ran as u32, "max_steps", 0u32),
        Ok((ran, SpuStepOutcome::Stop(code))) => (ran as u32, "stop", code),
        Ok((ran, SpuStepOutcome::Unimplemented(insn))) => (ran as u32, "unimplemented", insn),
        Err(_) => (0u32, "mem_err", 0u32),
    };

    mem.clear_reservation(0x8000_0000);
    let _ = (jc, flip, reason, detail, steps);
    });
}

pub(crate) fn poll_spurs_jobchains(kernel: &mut Lv2Kernel, mem: &MemoryBus) {
    let t0 = if kernel.bench_prof { Some(std::time::Instant::now()) } else { None };
    let mut jobs_ran = 0u64;
    for (&jc, (pc, name, running)) in kernel.spurs_jobchains.iter_mut() {
        if !*running || *pc == 0 {
            continue;
        }
        for _ in 0..256 {
            if *pc == 0 || !mem.is_mapped(*pc, 8) {
                break;
            }
            let flip = kernel.rsx.stats.flip_count;
            let Ok(cmd) = mem.read_u64(*pc) else { break };
            let tag = cmd & 7;
            if cmd == 0x7F || cmd == 6 {
                // CELL_SPURS_JOB_COMMAND_JTS: wait at *pc until PPU overwrites slot
                break;
            } else if cmd == 0 {
                // In SPURS JobChain2 ring buffers (e.g. EdgeAnim), 0x00 is NOP separating blocks.
                let next_cmd = mem.read_u64(pc.wrapping_add(8)).unwrap_or(0);
                if name == "EdgeAnim" || next_cmd == 0x7F || next_cmd >= 0x10000 {
                    *pc = pc.wrapping_add(8);
                } else {
                    *running = false;
                    break;
                }
            } else if cmd < 0x1000 {
                // Control opcodes: SYNC (0x01, 0x0A, 0x17), RET (4), NOP (5), FLUSH, GUARD
                *pc = pc.wrapping_add(8);
            } else if tag == 2 || tag == 3 {
                // CELL_SPURS_JOB_COMMAND_NEXT(ea) / CALL(ea)
                *pc = (cmd & !7) as u32;
            } else if tag == 7 {
                // CELL_SPURS_JOB_COMMAND_GUARD(ea)
                *pc = pc.wrapping_add(8);
            } else if tag == 0 {
                // CELL_SPURS_JOB_COMMAND_JOB(job_ea)
                let job_ea = cmd as u32;
                if mem.is_mapped(job_ea, 0x80) {
                    run_spurs_spu_job(mem, job_ea, jc, flip);
                    jobs_ran += 1;
                }
                *pc = pc.wrapping_add(8);
            } else {
                *pc = pc.wrapping_add(8);
            }
        }
    }
    if let Some(t) = t0 {
        kernel.prof_spu_ns += t.elapsed().as_nanos() as u64;
        kernel.prof_spu_jobs += jobs_ran;
    }
}

fn load_spurs_task(
    mem: &MemoryBus,
    taskset: u32,
    task_id: u32,
    elf_ea: u32,
    ts_args: u64,
    arg_ptr: u32,
) -> Option<crate::SpursTask> {
    if elf_ea == 0 || !mem.is_mapped(elf_ea, 52) {
        return None;
    }
    let magic = mem.read_u32(elf_ea).ok()?;
    if magic != 0x7F45_4C46 {
        return None;
    }
    let e_entry = mem.read_u32(elf_ea + 24).ok()?;
    let e_phoff = mem.read_u32(elf_ea + 28).ok()?;
    let e_phentsize = u32::from(mem.read_u16(elf_ea + 42).ok()?);
    let e_phnum = u32::from(mem.read_u16(elf_ea + 44).ok()?);

    let mut spu = Box::new(SpuThreadState::new(0x100 + task_id));
    for i in 0..e_phnum.min(32) {
        let ph = elf_ea.wrapping_add(e_phoff).wrapping_add(i * e_phentsize);
        if !mem.is_mapped(ph, 24) {
            continue;
        }
        let p_type = mem.read_u32(ph).ok()?;
        if p_type != 1 {
            continue;
        }
        let p_off = mem.read_u32(ph + 4).ok()?;
        let p_vaddr = mem.read_u32(ph + 8).ok()? as usize;
        let p_filesz = mem.read_u32(ph + 16).ok()? as usize;
        let p_memsz = mem.read_u32(ph + 20).ok()? as usize;
        if p_vaddr < SPU_LS_SIZE && p_filesz > 0 {
            let copy_len = p_filesz.min(SPU_LS_SIZE - p_vaddr);
            let _ = mem.read_bytes(
                elf_ea.wrapping_add(p_off),
                &mut spu.ls[p_vaddr..p_vaddr + copy_len],
            );
        }
        if p_memsz > p_filesz && p_vaddr + p_filesz < SPU_LS_SIZE {
            let z_start = p_vaddr + p_filesz;
            let z_end = (p_vaddr + p_memsz).min(SPU_LS_SIZE);
            spu.ls[z_start..z_end].fill(0);
        }
    }

    // Install SPURS Task Kernel syscall trap (`stop 0x2000`) at LS 0x0104 and guard at 0x0000
    spu.ls_write_u32(0x0000, 0x0000_2001);
    spu.ls_write_u32(0x0100, 0x0000_2000);
    spu.ls_write_u32(0x0104, 0x0000_2000);
    // SPURS kernel LS info slots (0x0170: task_id/spu_num, 0x01C0: taskset EA)
    spu.ls_write_u32(0x0170, task_id);
    spu.ls_write_u32(0x01C0, 0);
    spu.ls_write_u32(0x01C4, taskset);

    spu.pc = e_entry & 0x3FFFC;
    spu.gpr[0] = [0x0100, 0, 0, 0]; // return to SPURS exit trap
    spu.gpr[1] = [0x3FF80, 0, 0, 0]; // stack pointer
    // r3 = CellSpursTaskArgument (16 bytes from arg_ptr)
    if arg_ptr != 0 && mem.is_mapped(arg_ptr, 16) {
        let mut ab = [0u8; 16];
        if mem.read_bytes(arg_ptr, &mut ab).is_ok() {
            spu.gpr[3] = [
                u32::from_be_bytes([ab[0], ab[1], ab[2], ab[3]]),
                u32::from_be_bytes([ab[4], ab[5], ab[6], ab[7]]),
                u32::from_be_bytes([ab[8], ab[9], ab[10], ab[11]]),
                u32::from_be_bytes([ab[12], ab[13], ab[14], ab[15]]),
            ];
        }
    }
    // r4 = taskset args (u64 in word 0..1)
    spu.gpr[4] = [(ts_args >> 32) as u32, ts_args as u32, 0, 0];

    Some(crate::SpursTask {
        taskset,
        task_id,
        elf_ea,
        spu: Some(spu),
        async_worker: None,
        signaled: false,
        waiting_signal: true,
        exited: false,
        steps_total: 0,
        logged_fault: false,
    })
}

fn spawn_spurs_async_worker(
    mut spu: Box<SpuThreadState>,
    mem: std::sync::Arc<MemoryBus>,
    task_id: u32,
) -> crate::SpursAsyncWorker {
    let ctrl = std::sync::Arc::new((
        std::sync::Mutex::new(crate::SpursWorkerControl {
            pending_signals: 0,
            busy: false,
            completed_pairs: 0,
            shutdown: false,
        }),
        std::sync::Condvar::new(),
    ));
    let worker_ctrl = std::sync::Arc::clone(&ctrl);
    let handle = std::thread::Builder::new()
        .name(format!("cellforge-spu-{task_id}"))
        .spawn(move || {
            let mut spu_jit = cellforge_spu::SpuJit::new();
            let mut steps_total = 0u64;
            let mut exited = false;
            let mut logged_fault = false;
            loop {
                {
                    let mut c = worker_ctrl.0.lock().unwrap();
                    while c.pending_signals == 0 && !c.shutdown {
                        c = worker_ctrl.1.wait(c).unwrap();
                    }
                    if c.shutdown || exited {
                        c.busy = false;
                        c.pending_signals = 0;
                        worker_ctrl.1.notify_all();
                        break;
                    }
                    c.pending_signals -= 1;
                }
                spu.audio_dma_puts = 0;
                let mut remaining = 8_000_000usize;
                while remaining > 0 {
                    match spu_jit.run_batch(&mut spu, &mem, remaining, true) {
                        Ok((ran, SpuStepOutcome::Continue)) => {
                            steps_total += ran;
                            break;
                        }
                        Ok((ran, SpuStepOutcome::Stop(0x2000))) => {
                            steps_total += ran;
                            remaining = remaining.saturating_sub(ran as usize);
                            let sc = spu.gpr[3][0];
                            let ret_pc = spu.gpr[0][0] & 0x3FFFC;
                            match sc {
                                0 => {
                                    exited = true;
                                    break;
                                }
                                1 | 2 => {
                                    spu.gpr[3] = [0; 4];
                                    spu.pc = ret_pc;
                                    break;
                                }
                                3 => {
                                    spu.gpr[3] = [0; 4];
                                    spu.pc = ret_pc;
                                }
                                _ => {
                                    spu.gpr[3] = [0; 4];
                                    spu.pc = ret_pc;
                                    break;
                                }
                            }
                        }
                        Ok((ran, SpuStepOutcome::Stop(code))) => {
                            steps_total += ran;
                            if !logged_fault {
                                logged_fault = true;
                                eprintln!(
                                    "[SPURS-TASK] id={task_id} stop=0x{code:X} pc=0x{:04X} steps={steps_total}",
                                    spu.pc
                                );
                            }
                            exited = true;
                            break;
                        }
                        Ok((ran, SpuStepOutcome::Unimplemented(insn))) => {
                            steps_total += ran;
                            if !logged_fault {
                                logged_fault = true;
                                eprintln!(
                                    "[SPURS-TASK] id={task_id} UNIMPL insn=0x{insn:08X} pc=0x{:04X} steps={steps_total}",
                                    spu.pc
                                );
                            }
                            exited = true;
                            break;
                        }
                        Err(err) => {
                            if !logged_fault {
                                logged_fault = true;
                                eprintln!(
                                    "[SPURS-TASK] id={task_id} mem_err={err} pc=0x{:04X} steps={steps_total}",
                                    spu.pc
                                );
                            }
                            exited = true;
                            break;
                        }
                    }
                }
                let mut c = worker_ctrl.0.lock().unwrap();
                c.busy = false;
                c.completed_pairs += 1;
                worker_ctrl.1.notify_all();
            }
        })
        .ok();
    crate::SpursAsyncWorker { ctrl, handle }
}

pub(crate) fn poll_spurs_tasks(kernel: &mut Lv2Kernel, mem: &MemoryBus) {
    step_spurs_tasks_inner(kernel, mem, 4_000, false);
}

pub(crate) fn step_spurs_audio_block(kernel: &mut Lv2Kernel, mem: &MemoryBus) {
    step_spurs_tasks_inner(kernel, mem, 2_000_000, true);
}

fn step_spurs_tasks_inner(
    kernel: &mut Lv2Kernel,
    mem: &MemoryBus,
    max_steps: usize,
    stop_on_audio_pair: bool,
) {
    let t0 = if kernel.bench_prof { Some(std::time::Instant::now()) } else { None };
    for task in kernel.spurs_tasks.values_mut() {
        if task.exited || (task.waiting_signal && !task.signaled) {
            continue;
        }
        let Some(spu) = task.spu.as_mut() else {
            continue;
        };
        if task.signaled && task.waiting_signal {
            task.signaled = false;
            task.waiting_signal = false;
        }
        spu.audio_dma_puts = 0;
        let mut remaining = max_steps;
        while remaining > 0 {
            match SpuInterpreter.run_batch(spu, mem, remaining, stop_on_audio_pair) {
                Ok((ran, SpuStepOutcome::Continue)) => {
                    task.steps_total += ran;
                    break;
                }
                Ok((ran, SpuStepOutcome::Stop(0x2000))) => {
                    task.steps_total += ran;
                    remaining = remaining.saturating_sub(ran as usize);
                    let sc = spu.gpr[3][0];
                    let ret_pc = spu.gpr[0][0] & 0x3FFFC;
                    match sc {
                        0 => {
                            // CELL_SPURS_TASK_SYSCALL_EXIT
                            task.exited = true;
                            break;
                        }
                        1 => {
                            // CELL_SPURS_TASK_SYSCALL_YIELD
                            spu.gpr[3] = [0; 4];
                            spu.pc = ret_pc;
                            break;
                        }
                        2 => {
                            // CELL_SPURS_TASK_SYSCALL_WAIT_SIGNAL
                            spu.gpr[3] = [0; 4];
                            spu.pc = ret_pc;
                            if task.signaled {
                                task.signaled = false;
                            } else {
                                task.waiting_signal = true;
                                break;
                            }
                        }
                        3 => {
                            // CELL_SPURS_TASK_SYSCALL_POLL
                            let v = u32::from(task.signaled);
                            spu.gpr[3] = [v, 0, 0, 0];
                            spu.pc = ret_pc;
                        }
                        other => {
                            if !task.logged_fault {
                                task.logged_fault = true;
                                eprintln!(
                                    "[SPURS-TASK] id={} unknown syscall={} r4={:08X?} ret=0x{ret_pc:04X} steps={}",
                                    task.task_id, other, spu.gpr[4], task.steps_total
                                );
                            }
                            spu.gpr[3] = [0; 4];
                            spu.pc = ret_pc;
                            break;
                        }
                    }
                }
                Ok((ran, SpuStepOutcome::Stop(code))) => {
                    task.steps_total += ran;
                    if !task.logged_fault {
                        task.logged_fault = true;
                        eprintln!(
                            "[SPURS-TASK] id={} stop=0x{code:X} pc=0x{:04X} steps={}",
                            task.task_id, spu.pc, task.steps_total
                        );
                    }
                    task.exited = true;
                    break;
                }
                Ok((ran, SpuStepOutcome::Unimplemented(insn))) => {
                    task.steps_total += ran;
                    if !task.logged_fault {
                        task.logged_fault = true;
                        eprintln!(
                            "[SPURS-TASK] id={} UNIMPL insn=0x{insn:08X} pc=0x{:04X} steps={}",
                            task.task_id, spu.pc, task.steps_total
                        );
                    }
                    task.exited = true;
                    break;
                }
                Err(err) => {
                    if !task.logged_fault {
                        task.logged_fault = true;
                        eprintln!(
                            "[SPURS-TASK] id={} mem_err={err} pc=0x{:04X} lr=0x{:04X} lsa=0x{:X} eal=0x{:X} sz=0x{:X} r3={:08X?} r4={:08X?} steps={}",
                            task.task_id, spu.pc, spu.gpr[0][0], spu.mfc_lsa, spu.mfc_eal, spu.mfc_size, spu.gpr[3], spu.gpr[4], task.steps_total
                        );
                    }
                    task.exited = true;
                    break;
                }
            }
        }
    }
    if let Some(t) = t0 {
        kernel.prof_spu_ns += t.elapsed().as_nanos() as u64;
    }
}

fn sys_time_get_current_time(sec_ptr: u64, nsec_ptr: u64, mem: &MemoryBus) -> u64 {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    if sec_ptr != 0 {
        let Ok(a) = u32::try_from(sec_ptr) else {
            return CELL_EFAULT;
        };
        if mem.write_u64(a, dur.as_secs()).is_err() {
            return CELL_EFAULT;
        }
    }
    if nsec_ptr != 0 {
        let Ok(a) = u32::try_from(nsec_ptr) else {
            return CELL_EFAULT;
        };
        if mem.write_u64(a, u64::from(dur.subsec_nanos())).is_err() {
            return CELL_EFAULT;
        }
    }
    CELL_OK
}

fn sys_mmapper_allocate_address(
    kernel: &mut Lv2Kernel,
    args: [u64; 6],
    mem: &MemoryBus,
) -> u64 {
    let Ok(size) = u32::try_from(args[0]) else {
        return CELL_EINVAL;
    };
    let align_raw = u32::try_from(args[2]).unwrap_or(0x1000_0000);
    let align = if align_raw.is_power_of_two() && align_raw >= PAGE_SIZE {
        align_raw
    } else {
        0x1000_0000
    };
    let Ok(out_addr_ptr) = u32::try_from(args[3]) else {
        return CELL_EFAULT;
    };
    if size == 0 || out_addr_ptr == 0 || !mem.is_mapped(out_addr_ptr, 4) {
        return CELL_EFAULT;
    }
    let aligned = (kernel.next_mmapper_addr.saturating_add(align - 1)) & !(align - 1);
    let Some(end) = aligned.checked_add(size) else {
        return CELL_ENOMEM;
    };
    if end > 0xB000_0000 {
        return CELL_ENOMEM;
    }
    kernel.next_mmapper_addr = end;
    kernel.mmapper_addrs.insert(aligned, size);
    if mem.write_u32(out_addr_ptr, aligned).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_mmapper_allocate_shared_memory(
    kernel: &mut Lv2Kernel,
    args: [u64; 6],
    mem: &MemoryBus,
) -> u64 {
    let Ok(size) = u32::try_from(args[1]) else {
        return CELL_EINVAL;
    };
    let Ok(out_id_ptr) = u32::try_from(args[3]) else {
        return CELL_EFAULT;
    };
    if size == 0 || out_id_ptr == 0 || !mem.is_mapped(out_id_ptr, 4) {
        return CELL_EFAULT;
    }
    let id = kernel.next_shm_id;
    kernel.next_shm_id = kernel.next_shm_id.wrapping_add(1).max(1);
    let aligned_size = (size.saturating_add(PAGE_SIZE - 1)) & !(PAGE_SIZE - 1);
    kernel.shm_blocks.insert(id, aligned_size);
    if mem.write_u32(out_id_ptr, id).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_mmapper_map_shared_memory(
    kernel: &mut Lv2Kernel,
    args: [u64; 6],
    mem: &MemoryBus,
) -> u64 {
    let Ok(start_addr) = u32::try_from(args[0]) else {
        return CELL_EINVAL;
    };
    let mem_id = args[1] as u32;
    let Some(&size) = kernel.shm_blocks.get(&mem_id) else {
        return CELL_ESRCH;
    };
    if !mem.is_mapped(start_addr, size) && mem.map_region(start_addr, size).is_err() {
        return CELL_ENOMEM;
    }
    CELL_OK
}

fn sys_mmapper_search_and_map(
    kernel: &mut Lv2Kernel,
    args: [u64; 6],
    mem: &MemoryBus,
) -> u64 {
    let Ok(start_addr) = u32::try_from(args[0]) else {
        return CELL_EINVAL;
    };
    let mem_id = args[1] as u32;
    let Ok(out_addr_ptr) = u32::try_from(args[3]) else {
        return CELL_EFAULT;
    };
    let Some(&size) = kernel.shm_blocks.get(&mem_id) else {
        return CELL_ESRCH;
    };
    if out_addr_ptr == 0 || !mem.is_mapped(out_addr_ptr, 4) {
        return CELL_EFAULT;
    }
    let region_size = kernel.mmapper_addrs.get(&start_addr).copied().unwrap_or(0x1000_0000);
    let mut cursor = start_addr;
    let limit = start_addr.saturating_add(region_size);
    while cursor.saturating_add(size) <= limit {
        if !mem.is_mapped(cursor, size) {
            if mem.map_region(cursor, size).is_err() {
                return CELL_ENOMEM;
            }
            if mem.write_u32(out_addr_ptr, cursor).is_err() {
                return CELL_EFAULT;
            }
            return CELL_OK;
        }
        cursor = cursor.saturating_add(PAGE_SIZE);
    }
    CELL_ENOMEM
}

fn sys_memory_get_user_memory_size(kernel: &Lv2Kernel, out_ptr: u64, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 8) {
        return CELL_EFAULT;
    }
    let total: u32 = 213 * 1024 * 1024; // 213 MiB PS3 GameOS user RAM
    let used: u32 = kernel.allocations.values().copied().sum();
    let avail = total.saturating_sub(used);
    if mem.write_u32(addr, total).is_err() || mem.write_u32(addr + 4, avail).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_spu_thread_initialize(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let Ok(out_id_addr) = u32::try_from(args[0]) else {
        return CELL_EFAULT;
    };
    let Ok(img_addr) = u32::try_from(args[1]) else {
        return CELL_EFAULT;
    };
    let Ok(img_len) = u32::try_from(args[2]) else {
        return CELL_EINVAL;
    };
    let entry_pc = args[3] as u32;
    if out_id_addr == 0 || !mem.is_mapped(out_id_addr, 4) || (img_len as usize) > SPU_LS_SIZE {
        return CELL_EFAULT;
    }

    let id = kernel.next_spu_id;
    kernel.next_spu_id = kernel.next_spu_id.wrapping_add(1).max(1);
    let mut spu = SpuThreadState::new(id);
    spu.pc = entry_pc;
    if img_len > 0 && mem.read_bytes(img_addr, &mut spu.ls[..img_len as usize]).is_err() {
        return CELL_EFAULT;
    }
    if mem.write_u32(out_id_addr, id).is_err() {
        return CELL_EFAULT;
    }
    kernel.spu_threads.insert(id, spu);
    CELL_OK
}

fn sys_spu_thread_run(kernel: &mut Lv2Kernel, spu_id: u32, max_steps: u64, mem: &MemoryBus) -> u64 {
    let Some(spu) = kernel.spu_threads.get_mut(&spu_id) else {
        return CELL_ESRCH;
    };
    let limit = if max_steps == 0 { 100_000 } else { max_steps };
    let mut interp = SpuInterpreter;
    for _ in 0..limit {
        match interp.step(spu, mem) {
            Ok(SpuStepOutcome::Continue) => {}
            Ok(SpuStepOutcome::Stop(_)) => return CELL_OK,
            Ok(SpuStepOutcome::Unimplemented(_)) => return CELL_EINVAL,
            Err(_) => return CELL_EFAULT,
        }
    }
    CELL_OK
}

fn hle_audio_port_open(
    kernel: &mut Lv2Kernel,
    param_ptr: u64,
    out_port_ptr: u64,
    mem: &MemoryBus,
) -> u64 {
    let Ok(p_addr) = u32::try_from(param_ptr) else {
        return CELL_EFAULT;
    };
    let Ok(o_addr) = u32::try_from(out_port_ptr) else {
        return CELL_EFAULT;
    };
    if p_addr == 0 || o_addr == 0 || !mem.is_mapped(p_addr, 32) || !mem.is_mapped(o_addr, 4) {
        return CELL_EFAULT;
    }
    let Ok(n_channel) = mem.read_u64(p_addr) else {
        return CELL_EFAULT;
    };
    let Ok(n_block) = mem.read_u64(p_addr + 8) else {
        return CELL_EFAULT;
    };
    let Ok(attr) = mem.read_u64(p_addr + 16) else {
        return CELL_EFAULT;
    };
    let Ok(ch_u32) = u32::try_from(n_channel) else {
        return CELL_EINVAL;
    };
    let Ok(blk_u32) = u32::try_from(n_block) else {
        return CELL_EINVAL;
    };
    // PS3 CELL_AUDIO_PORTATTR_INITLEVEL = 0x1000; otherwise level defaults to 1.0
    let level = if (attr & 0x1000) != 0 {
        mem.read_u32(p_addr + 24)
            .map(f32::from_bits)
            .unwrap_or(1.0)
    } else {
        1.0
    };
    match kernel.audio.port_open(mem, ch_u32, blk_u32, level) {
        Ok(port) => {
            if mem.write_u32(o_addr, port).is_err() {
                let _ = kernel.audio.port_close(port);
                return CELL_EFAULT;
            }
            CELL_OK
        }
        Err(_) => CELL_EINVAL,
    }
}

fn hle_audio_get_port_config(
    kernel: &Lv2Kernel,
    port: u32,
    out_cfg_ptr: u64,
    mem: &MemoryBus,
) -> u64 {
    let Ok(addr) = u32::try_from(out_cfg_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 32) {
        return CELL_EFAULT;
    }
    let Ok(cfg) = kernel.audio.get_port_config(port) else {
        return CELL_EINVAL;
    };
    // CellAudioPortConfig (32 bytes BE): readIndexAddr(u32), status(u32), nChannel(u64), nBlock(u64), portSize(u32), portAddr(u32)
    let mut buf = [0u8; 32];
    buf[0..4].copy_from_slice(&cfg.read_index_addr.to_be_bytes());
    buf[4..8].copy_from_slice(&cfg.status.to_be_bytes());
    buf[8..16].copy_from_slice(&cfg.n_channel.to_be_bytes());
    buf[16..24].copy_from_slice(&cfg.n_block.to_be_bytes());
    buf[24..28].copy_from_slice(&cfg.port_size.to_be_bytes());
    buf[28..32].copy_from_slice(&cfg.port_addr.to_be_bytes());
    if mem.write_bytes(addr, &buf).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn hle_sysutil_get_param_int(id: u32, out_ptr: u64, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 4) {
        return CELL_EFAULT;
    }
    let val: i32 = match id {
        0x0111 => 1, // CELL_SYSUTIL_SYSTEMPARAM_ID_LANG -> English (1)
        0x0112 => 1, // ENTER_BUTTON_ASSIGN -> Cross (1)
        _ => 0,
    };
    if mem.write_u32(addr, val as u32).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

const GCM_CTX_ADDR: u32 = 0x2F90_0000;
const GCM_CTRL_ADDR: u32 = 0x2F92_0000;

pub(crate) fn drain_gcm_fifo(kernel: &mut Lv2Kernel, mem: &MemoryBus) {
    let t0 = if kernel.bench_prof { Some(std::time::Instant::now()) } else { None };
    let io_base = kernel.gcm_io_address;
    if io_base == 0 || !mem.is_mapped(GCM_CTRL_ADDR, 12) {
        return;
    }
    kernel.rsx.io_base = io_base;
    let Ok(ctrl_put) = mem.read_u32(GCM_CTRL_ADDR) else {
        return;
    };
    let Ok(ctrl_get) = mem.read_u32(GCM_CTRL_ADDR + 4) else {
        return;
    };
    if ctrl_put == ctrl_get || ctrl_put >= kernel.gcm_io_size || ctrl_get >= kernel.gcm_io_size {
        return;
    }
    let get_addr = io_base.wrapping_add(ctrl_get);
    let put_addr = io_base.wrapping_add(ctrl_put);
    let new_get_addr = kernel.rsx.process_fifo(mem, get_addr, put_addr, 250_000);
    let new_get_off = new_get_addr.wrapping_sub(io_base);
    let _ = mem.write_u32(GCM_CTRL_ADDR + 4, new_get_off);
    if let Some(t) = t0 {
        kernel.prof_gcm_ns += t.elapsed().as_nanos() as u64;
    }
}

fn hle_gcm_init(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    if kernel.rsx.init_vram(mem).is_err() {
        return CELL_ENOMEM;
    }
    let ctx_ptr_out = u32::try_from(args[0]).unwrap_or(0);
    let cmd_size = u32::try_from(args[1]).unwrap_or(0x40000);
    let io_size = u32::try_from(args[2]).unwrap_or(0x0010_0000);
    let io_addr = u32::try_from(args[3]).unwrap_or(0);

    if io_addr != 0 {
        kernel.gcm_io_address = io_addr;
        kernel.gcm_io_size = io_size;
        if ctx_ptr_out != 0 && mem.is_mapped(ctx_ptr_out, 4) {
            if !mem.is_mapped(GCM_CTX_ADDR, PAGE_SIZE)
                && mem.map_region(GCM_CTX_ADDR, PAGE_SIZE).is_err()
            {
                return CELL_ENOMEM;
            }
            let begin = io_addr;
            let end = io_addr.saturating_add(cmd_size.saturating_sub(4));
            let cb_opd = kernel
                .hle
                .lookup_opd_addr("cellGcmSys", 0xFFFF_0001)
                .unwrap_or(0);
            let _ = mem.write_u32(GCM_CTX_ADDR, begin);
            let _ = mem.write_u32(GCM_CTX_ADDR + 4, end);
            let _ = mem.write_u32(GCM_CTX_ADDR + 8, begin); // current
            let _ = mem.write_u32(GCM_CTX_ADDR + 12, cb_opd); // callback OPD
            let _ = mem.write_u32(ctx_ptr_out, GCM_CTX_ADDR);
        }
    }
    CELL_OK
}

fn hle_gcm_address_to_offset(
    kernel: &Lv2Kernel,
    address: u64,
    out_offset_ptr: u64,
    mem: &MemoryBus,
) -> u64 {
    let Ok(addr) = u32::try_from(address) else {
        return CELL_EINVAL;
    };
    let Ok(out_ptr) = u32::try_from(out_offset_ptr) else {
        return CELL_EFAULT;
    };
    if out_ptr == 0 || !mem.is_mapped(out_ptr, 4) {
        return CELL_EFAULT;
    }
    let offset = if addr >= RSX_VRAM_BASE && addr < RSX_VRAM_BASE.saturating_add(0x1000_0000) {
        addr - RSX_VRAM_BASE
    } else if kernel.gcm_io_address != 0
        && addr >= kernel.gcm_io_address
        && addr < kernel.gcm_io_address.saturating_add(kernel.gcm_io_size)
    {
        addr - kernel.gcm_io_address
    } else {
        addr
    };
    if mem.write_u32(out_ptr, offset).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn hle_gcm_get_config(kernel: &Lv2Kernel, out_ptr: u64, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 24) {
        return CELL_EFAULT;
    }
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&RSX_VRAM_BASE.to_be_bytes());
    buf[4..8].copy_from_slice(&kernel.gcm_io_address.to_be_bytes()); // ioAddress
    buf[8..12].copy_from_slice(&RSX_VRAM_INITIAL_SIZE.to_be_bytes());
    buf[12..16].copy_from_slice(&kernel.gcm_io_size.to_be_bytes()); // ioSize
    buf[16..20].copy_from_slice(&650_000_000u32.to_be_bytes()); // memoryFrequency
    buf[20..24].copy_from_slice(&500_000_000u32.to_be_bytes()); // coreFrequency
    if mem.write_bytes(addr, &buf).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn hle_pad_get_info2(kernel: &Lv2Kernel, out_ptr: u64, mem: &MemoryBus) -> u64 {
    let Ok(addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 124) {
        return CELL_EFAULT;
    }
    // CellPadInfo2 (124 bytes BE): max_connect(u32), now_connect(u32), system_info(u32),
    // port_status[7](u32), port_setting[7](u32), device_capability[7](u32), device_type[7](u32)
    let mut buf = [0u8; 124];
    buf[0..4].copy_from_slice(&4u32.to_be_bytes());
    buf[4..8].copy_from_slice(&kernel.input.connected_count().to_be_bytes());
    for port in 0..4 {
        let st = kernel.input.get_state(port);
        if st.connected {
            let off = 12 + port * 4;
            buf[off..off + 4].copy_from_slice(&1u32.to_be_bytes());
        }
    }
    if mem.write_bytes(addr, &buf).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

fn sys_fs_open(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let path = match read_guest_cstring(mem, args[0], 1024) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let flags = args[1] as u32;
    let Ok(out_fd_addr) = u32::try_from(args[2]) else {
        return CELL_EFAULT;
    };
    if out_fd_addr == 0 || !mem.is_mapped(out_fd_addr, 4) {
        return CELL_EFAULT;
    }
    match kernel.vfs.open(&path, flags) {
        Ok(fd) => {
            if kernel.opened_files.len() < 128 {
                kernel.opened_files.push((path, true));
            } else if let Some(last) = kernel.opened_files.last_mut() {
                *last = (path, true);
            }
            if mem.write_u32(out_fd_addr, fd).is_err() {
                let _ = kernel.vfs.close(fd);
                return CELL_EFAULT;
            }
            CELL_OK
        }
        Err(code) => {
            if kernel.opened_files.len() < 128 {
                kernel.opened_files.push((path, false));
            } else if let Some(last) = kernel.opened_files.last_mut() {
                *last = (path, false);
            }
            code
        }
    }
}

fn sys_fs_read(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let fd = args[0] as u32;
    let Ok(buf_addr) = u32::try_from(args[1]) else {
        return CELL_EFAULT;
    };
    let Ok(nbytes) = u32::try_from(args[2]) else {
        return CELL_EINVAL;
    };
    let out_addr = if args[3] != 0 {
        let Ok(a) = u32::try_from(args[3]) else {
            return CELL_EFAULT;
        };
        if !mem.is_mapped(a, 8) {
            return CELL_EFAULT;
        }
        Some(a)
    } else {
        None
    };
    if nbytes > 0 && !mem.is_mapped(buf_addr, nbytes) {
        return CELL_EFAULT;
    }
    if !kernel.vfs.has_fd(fd) {
        return crate::CELL_EBADF;
    }
    let mut chunk = [0u8; 65536];
    let mut total: u64 = 0;
    let mut remaining = nbytes as usize;
    let mut cursor = buf_addr;
    while remaining > 0 {
        let step = remaining.min(chunk.len());
        let n = match kernel.vfs.read(fd, &mut chunk[..step]) {
            Ok(n) => n,
            Err(code) => return code,
        };
        if n == 0 {
            break;
        }
        if mem.write_bytes(cursor, &chunk[..n]).is_err() {
            return CELL_EFAULT;
        }
        cursor = cursor.wrapping_add(n as u32);
        total += n as u64;
        remaining -= n;
        if n < step {
            break;
        }
    }
    if let Some(a) = out_addr {
        if mem.write_u64(a, total).is_err() {
            return CELL_EFAULT;
        }
    }
    CELL_OK
}

fn sys_fs_write(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let fd = args[0] as u32;
    let Ok(buf_addr) = u32::try_from(args[1]) else {
        return CELL_EFAULT;
    };
    let Ok(nbytes) = u32::try_from(args[2]) else {
        return CELL_EINVAL;
    };
    let out_addr = if args[3] != 0 {
        let Ok(a) = u32::try_from(args[3]) else {
            return CELL_EFAULT;
        };
        if !mem.is_mapped(a, 8) {
            return CELL_EFAULT;
        }
        Some(a)
    } else {
        None
    };
    if nbytes > 0 && !mem.is_mapped(buf_addr, nbytes) {
        return CELL_EFAULT;
    }
    if !kernel.vfs.has_fd(fd) {
        return crate::CELL_EBADF;
    }
    let mut chunk = [0u8; 65536];
    let mut total: u64 = 0;
    let mut remaining = nbytes as usize;
    let mut cursor = buf_addr;
    while remaining > 0 {
        let step = remaining.min(chunk.len());
        if mem.read_bytes(cursor, &mut chunk[..step]).is_err() {
            return CELL_EFAULT;
        }
        let n = match kernel.vfs.write(fd, &chunk[..step]) {
            Ok(n) => n,
            Err(code) => return code,
        };
        cursor = cursor.wrapping_add(n as u32);
        total += n as u64;
        remaining -= n;
        if n < step {
            break;
        }
    }
    if let Some(a) = out_addr {
        if mem.write_u64(a, total).is_err() {
            return CELL_EFAULT;
        }
    }
    CELL_OK
}

fn sys_fs_lseek(kernel: &mut Lv2Kernel, args: [u64; 6], mem: &MemoryBus) -> u64 {
    let fd = args[0] as u32;
    let offset = args[1] as i64;
    let whence = args[2] as u32;
    let pos = match kernel.vfs.lseek(fd, offset, whence) {
        Ok(p) => p,
        Err(code) => return code,
    };
    if args[3] != 0 {
        let Ok(out_addr) = u32::try_from(args[3]) else {
            return CELL_EFAULT;
        };
        if mem.write_u64(out_addr, pos).is_err() {
            return CELL_EFAULT;
        }
    }
    CELL_OK
}

fn sys_fs_stat(kernel: &Lv2Kernel, path_ptr: u64, out_ptr: u64, mem: &MemoryBus) -> u64 {
    let path = match read_guest_cstring(mem, path_ptr, 1024) {
        Ok(p) => p,
        Err(code) => return code,
    };
    match kernel.vfs.stat(&path) {
        Ok((mode, size)) => write_cell_fs_stat(mem, out_ptr, mode, size),
        Err(code) => code,
    }
}

fn run_spurs_workload(
    spurs_ea: u32,
    wid: u32,
    ready_val: u32,
    pm_ea: u32,
    pm_size: u32,
    data: u64,
    name: &str,
    mem: &MemoryBus,
) {
    const PM_LS_BASE: usize = 0x0A00;
    let sz = (pm_size as usize).min(SPU_LS_SIZE.saturating_sub(PM_LS_BASE));
    if pm_ea == 0 || sz == 0 || !mem.is_mapped(pm_ea, sz as u32) {
        return;
    }
    let mut spu = SpuThreadState::new(wid);
    if mem
        .read_bytes(pm_ea, &mut spu.ls[PM_LS_BASE..PM_LS_BASE + sz])
        .is_err()
    {
        return;
    }
    // SPURS 2.x Kernel entry traps at LS 0x0200..0x0280 (keeping LS 0x0100..0x0180 free
    // as SPURS atomic GETLLAR/PUTLLC scratch buffer!).
    for slot in 0..32u32 {
        let stop_insn = 0x0000_0100u32 | slot;
        let off = 0x0200 + (slot as usize) * 4;
        spu.ls[off..off + 4].copy_from_slice(&stop_insn.to_be_bytes());
    }
    // Sony SPURS 2.x Kernel Context at LS 0x1C0..0x1F0:
    //   0x1C0..0x1C8: u64 spurs_ea
    //   0x1C8..0x1CC: u32 spu_num (0)
    //   0x1DC..0x1E0: u32 wid
    //   0x1E0..0x1E4: u32 kernel_entry (0x0200 -> cellSpursModuleExit)
    //   0x1E4..0x1E8: u32 kernel_poll  (0x0204 -> cellSpursModulePollStatus)
    spu.ls[0x1C0..0x1C8].copy_from_slice(&u64::from(spurs_ea).to_be_bytes());
    spu.ls[0x1C8..0x1CC].copy_from_slice(&0u32.to_be_bytes());
    spu.ls[0x1DC..0x1E0].copy_from_slice(&wid.to_be_bytes());
    spu.ls[0x1E0..0x1E4].copy_from_slice(&0x0000_0200u32.to_be_bytes());
    spu.ls[0x1E4..0x1E8].copy_from_slice(&0x0000_0204u32.to_be_bytes());

    spu.pc = PM_LS_BASE as u32;
    spu.gpr[0] = [0x0000_0200, 0, 0, 0]; // $lr -> cellSpursModuleExit
    spu.gpr[1] = [0x0003_FFE0, 0x0003_FFE0, 0, 0]; // $sp
    spu.gpr[3] = [0x0000_01C0, 0, 0, 0]; // kernel context
    spu.gpr[4] = [(data >> 32) as u32, data as u32, 0, 0]; // uint64_t data
    spu.gpr[5] = [0, 0, 0, 0]; // is_preempted = 0

    let mut interp = SpuInterpreter;
    let mut total_steps = 0u64;
    let mut last_outcome = SpuStepOutcome::Continue;
    while total_steps < 50_000_000 {
        match interp.step(&mut spu, mem) {
            Ok(SpuStepOutcome::Continue) => {
                total_steps += 1;
            }
            Ok(SpuStepOutcome::Stop(0x101)) => {
                // cellSpursModulePollStatus / kernel syscall -> return 0 (no preemption)
                spu.gpr[3] = [0, 0, 0, 0];
                spu.pc = spu.gpr[0][0] & 0x3FFFC;
                spu.stopped = false;
                total_steps += 1;
            }
            Ok(SpuStepOutcome::Stop(code)) => {
                last_outcome = SpuStepOutcome::Stop(code);
                break;
            }
            Ok(other) => {
                last_outcome = other;
                break;
            }
            Err(e) => {
                eprintln!("[SPURS-WL] {name} wid={wid} err={e:?} at pc=0x{:X} steps={total_steps}", spu.pc);
                return;
            }
        }
    }
    static LOG_CNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        eprintln!(
            "[SPURS-WL] {name} wid={wid} val={ready_val} ran {total_steps} steps -> {last_outcome:?} (pc=0x{:X})",
            spu.pc
        );
    }
}
