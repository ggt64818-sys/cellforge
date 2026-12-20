mod reservation;

use std::cell::Cell;
use std::ptr;
use std::slice;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::RwLock;

thread_local! {
    static BATCH_READ_LOCK_DEPTH: Cell<u32> = const { Cell::new(0) };
}

use reservation::ReservationTable;
use thiserror::Error;
use windows_sys::Win32::Foundation::GetLastError;
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS,
    PAGE_READWRITE,
};

pub const PAGE_SIZE: u32 = 0x10000;
pub const NUM_PAGES: usize = 65536;
pub const MAIN_RAM_BASE: u32 = 0x2000_0000;
pub const STACK_BASE: u32 = 0xD000_0000;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MemoryError {
    #[error("unmapped memory access at 0x{0:08X}")]
    Unmapped(u32),
    #[error("memory region already mapped at 0x{0:08X}")]
    AlreadyMapped(u32),
    #[error("invalid memory range 0x{addr:08X}..+{len:#X}")]
    InvalidRange { addr: u32, len: u32 },
    #[error("out of memory")]
    OutOfMemory,
    #[error("Win32 VirtualAlloc/VirtualFree error: {0}")]
    Win32(u32),
}

pub struct MemoryBus {
    base: *mut u8,
    pages: Box<[AtomicU8]>,
    map_lock: RwLock<()>,
    reservations: ReservationTable,
}

// SAFETY: `base` points to a process-lifetime 4 GiB VirtualAlloc reservation whose
// committed pages are tracked atomically in `pages` and mutated safely via `MemoryBus`.
unsafe impl Send for MemoryBus {}
unsafe impl Sync for MemoryBus {}

impl Drop for MemoryBus {
    fn drop(&mut self) {
        if !self.base.is_null() {
            unsafe {
                VirtualFree(self.base.cast(), 0, MEM_RELEASE);
            }
        }
    }
}

impl MemoryBus {
    pub fn new() -> Result<Self, MemoryError> {
        let base = unsafe { VirtualAlloc(ptr::null(), 1usize << 32, MEM_RESERVE, PAGE_NOACCESS) };
        if base.is_null() {
            let err = unsafe { GetLastError() };
            return Err(MemoryError::Win32(err));
        }

        let pages = (0..NUM_PAGES)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Ok(Self {
            base: base.cast::<u8>(),
            pages,
            map_lock: RwLock::new(()),
            reservations: ReservationTable::new(),
        })
    }

    pub fn map_region(&self, addr: u32, size: u32) -> Result<(), MemoryError> {
        if size == 0 || (addr % PAGE_SIZE) != 0 || (size % PAGE_SIZE) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: size });
        }
        let end = u64::from(addr) + u64::from(size);
        if end > (1u64 << 32) {
            return Err(MemoryError::InvalidRange { addr, len: size });
        }

        let _guard = self.map_lock.write().unwrap();
        let start_page = (addr / PAGE_SIZE) as usize;
        let page_count = (size / PAGE_SIZE) as usize;

        for idx in start_page..(start_page + page_count) {
            if self.pages[idx].load(Ordering::Acquire) != 0 {
                return Err(MemoryError::AlreadyMapped((idx as u32) * PAGE_SIZE));
            }
        }

        let ptr = unsafe { self.base.add(addr as usize) };
        let res = unsafe { VirtualAlloc(ptr.cast(), size as usize, MEM_COMMIT, PAGE_READWRITE) };
        if res.is_null() {
            let err = unsafe { GetLastError() };
            return Err(MemoryError::Win32(err));
        }

        for idx in start_page..(start_page + page_count) {
            self.pages[idx].store(1, Ordering::Release);
        }
        Ok(())
    }

    pub fn unmap_region(&self, addr: u32, size: u32) -> Result<(), MemoryError> {
        if size == 0 || (addr % PAGE_SIZE) != 0 || (size % PAGE_SIZE) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: size });
        }
        let end = u64::from(addr) + u64::from(size);
        if end > (1u64 << 32) {
            return Err(MemoryError::InvalidRange { addr, len: size });
        }

        let _guard = self.map_lock.write().unwrap();
        let start_page = (addr / PAGE_SIZE) as usize;
        let page_count = (size / PAGE_SIZE) as usize;

        for idx in start_page..(start_page + page_count) {
            if self.pages[idx].load(Ordering::Acquire) == 0 {
                return Err(MemoryError::Unmapped((idx as u32) * PAGE_SIZE));
            }
        }

        for idx in start_page..(start_page + page_count) {
            self.pages[idx].store(0, Ordering::Release);
        }

        let ptr = unsafe { self.base.add(addr as usize) };
        let ok = unsafe { VirtualFree(ptr.cast(), size as usize, MEM_DECOMMIT) };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            return Err(MemoryError::Win32(err));
        }
        self.reservations.invalidate_range(addr, size);
        Ok(())
    }

    pub fn is_mapped(&self, addr: u32, len: u32) -> bool {
        self.check_range(addr, len).is_ok()
    }

    fn check_range(&self, addr: u32, len: u32) -> Result<(), MemoryError> {
        if len == 0 {
            return Ok(());
        }
        let end = u64::from(addr) + u64::from(len);
        if end > (1u64 << 32) {
            return Err(MemoryError::InvalidRange { addr, len });
        }
        let start_page = (addr / PAGE_SIZE) as usize;
        let end_page = ((end - 1) / u64::from(PAGE_SIZE)) as usize;
        for idx in start_page..=end_page {
            if self.pages[idx].load(Ordering::Acquire) == 0 {
                let fault_addr = if idx == start_page {
                    addr
                } else {
                    (idx as u32) * PAGE_SIZE
                };
                return Err(MemoryError::Unmapped(fault_addr));
            }
        }
        Ok(())
    }

    /// Holds `map_lock.read()` once and passes a validated `&[AtomicU8]` slice over
    /// `[addr, addr + len)` to `f`. Ideal for high-throughput RSX rasterization and blits
    /// without per-pixel lock acquisitions or page-table walks.
    pub fn with_mapped_atomic<R>(
        &self,
        addr: u32,
        len: u32,
        f: impl FnOnce(&[AtomicU8]) -> R,
    ) -> Result<R, MemoryError> {
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, len)?;
        let slice = if len == 0 {
            &[]
        } else {
            // SAFETY: `_guard` prevents concurrent `unmap_region` decommit, `check_range`
            // verified every covered page is committed, and `AtomicU8` avoids data-race UB.
            unsafe { slice::from_raw_parts(self.base.add(addr as usize).cast::<AtomicU8>(), len as usize) }
        };
        Ok(f(slice))
    }

    pub fn read_bytes(&self, addr: u32, out: &mut [u8]) -> Result<(), MemoryError> {
        let len = u32::try_from(out.len()).map_err(|_| MemoryError::InvalidRange {
            addr,
            len: u32::MAX,
        })?;
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, len)?;
        if !out.is_empty() {
            // SAFETY: `_guard` prevents concurrent `unmap_region` decommit, `check_range`
            // verified every covered page is committed, and atomic loads avoid data-race UB.
            let mut i = 0usize;
            let n = out.len();
            let base_ptr = unsafe { self.base.add(addr as usize) };
            while i < n && ((base_ptr as usize + i) & 7) != 0 {
                out[i] = unsafe { (*base_ptr.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed) };
                i += 1;
            }
            while i + 8 <= n {
                let v = unsafe { (*base_ptr.add(i).cast::<AtomicU64>()).load(Ordering::Relaxed) };
                out[i..i + 8].copy_from_slice(&v.to_ne_bytes());
                i += 8;
            }
            while i < n {
                out[i] = unsafe { (*base_ptr.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed) };
                i += 1;
            }
        }
        Ok(())
    }

    pub fn write_bytes(&self, addr: u32, data: &[u8]) -> Result<(), MemoryError> {
        let len = u32::try_from(data.len()).map_err(|_| MemoryError::InvalidRange {
            addr,
            len: u32::MAX,
        })?;
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, len)?;
        if !data.is_empty() {
            // SAFETY: `_guard` prevents concurrent `unmap_region` decommit, `check_range`
            // verified every covered page is committed, and atomic stores avoid data-race UB.
            let mut i = 0usize;
            let n = data.len();
            let base_ptr = unsafe { self.base.add(addr as usize) };
            while i < n && ((base_ptr as usize + i) & 7) != 0 {
                unsafe { (*base_ptr.add(i).cast::<AtomicU8>()).store(data[i], Ordering::Relaxed) };
                i += 1;
            }
            while i + 8 <= n {
                let v = u64::from_ne_bytes(data[i..i + 8].try_into().unwrap());
                unsafe { (*base_ptr.add(i).cast::<AtomicU64>()).store(v, Ordering::Relaxed) };
                i += 8;
            }
            while i < n {
                unsafe { (*base_ptr.add(i).cast::<AtomicU8>()).store(data[i], Ordering::Relaxed) };
                i += 1;
            }
            self.reservations.invalidate_range(addr, len);
        }
        Ok(())
    }

    /// Returns raw `(base, pages, active_reservations)` pointers for JIT fast-path loads/stores.
    ///
    /// # Safety
    /// Must only be dereferenced while holding `with_batch_read_lock` so pages cannot be unmapped.
    #[inline]
    pub fn jit_raw_ptrs(&self) -> (*mut u8, *const u8, *const usize) {
        (
            self.base,
            self.pages.as_ptr().cast::<u8>(),
            self.reservations.active_count_ptr(),
        )
    }

    /// Holds `map_lock.read()` once for the duration of `f` on the current thread so
    /// hot scalar reads/writes (`read_u8..64`, `write_u8..64`) skip redundant lock acquisitions.
    pub fn with_batch_read_lock<R>(&self, f: impl FnOnce() -> R) -> R {
        struct DepthGuard;
        impl Drop for DepthGuard {
            fn drop(&mut self) {
                BATCH_READ_LOCK_DEPTH.with(|d| d.set(d.get() - 1));
            }
        }
        let _lock = self.map_lock.read().unwrap();
        BATCH_READ_LOCK_DEPTH.with(|d| d.set(d.get() + 1));
        let _dg = DepthGuard;
        f()
    }

    #[inline]
    pub fn read_u8(&self, addr: u32) -> Result<u8, MemoryError> {
        let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
        let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
        if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
            return Err(MemoryError::Unmapped(addr));
        }
        // SAFETY: read lock prevents concurrent unmap and page is committed.
        Ok(unsafe { (*self.base.add(addr as usize).cast::<AtomicU8>()).load(Ordering::Relaxed) })
    }

    #[inline]
    pub fn read_u16(&self, addr: u32) -> Result<u16, MemoryError> {
        if (addr & 0xFFFF) <= 0xFFFE {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let p = unsafe { self.base.add(addr as usize) };
            let b0 = unsafe { (*p.cast::<AtomicU8>()).load(Ordering::Relaxed) };
            let b1 = unsafe { (*p.add(1).cast::<AtomicU8>()).load(Ordering::Relaxed) };
            return Ok(u16::from_be_bytes([b0, b1]));
        }
        let mut buf = [0u8; 2];
        self.read_bytes(addr, &mut buf)?;
        Ok(u16::from_be_bytes(buf))
    }

    #[inline]
    pub fn read_u32(&self, addr: u32) -> Result<u32, MemoryError> {
        if (addr & 0xFFFF) <= 0xFFFC {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let p = unsafe { self.base.add(addr as usize) };
            if (addr & 3) == 0 {
                let raw = unsafe { (*p.cast::<AtomicU32>()).load(Ordering::Relaxed) };
                return Ok(u32::from_be(raw));
            }
            let b = [
                unsafe { (*p.cast::<AtomicU8>()).load(Ordering::Relaxed) },
                unsafe { (*p.add(1).cast::<AtomicU8>()).load(Ordering::Relaxed) },
                unsafe { (*p.add(2).cast::<AtomicU8>()).load(Ordering::Relaxed) },
                unsafe { (*p.add(3).cast::<AtomicU8>()).load(Ordering::Relaxed) },
            ];
            return Ok(u32::from_be_bytes(b));
        }
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(u32::from_be_bytes(buf))
    }

    #[inline]
    pub fn read_u64(&self, addr: u32) -> Result<u64, MemoryError> {
        if (addr & 0xFFFF) <= 0xFFF8 {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let p = unsafe { self.base.add(addr as usize) };
            if (addr & 7) == 0 {
                let raw = unsafe { (*p.cast::<AtomicU64>()).load(Ordering::Relaxed) };
                return Ok(u64::from_be(raw));
            }
            let mut b = [0u8; 8];
            for (i, slot) in b.iter_mut().enumerate() {
                *slot = unsafe { (*p.add(i).cast::<AtomicU8>()).load(Ordering::Relaxed) };
            }
            return Ok(u64::from_be_bytes(b));
        }
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(u64::from_be_bytes(buf))
    }

    #[inline]
    pub fn write_u8(&self, addr: u32, val: u8) -> Result<(), MemoryError> {
        let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
        let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
        if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
            return Err(MemoryError::Unmapped(addr));
        }
        unsafe { (*self.base.add(addr as usize).cast::<AtomicU8>()).store(val, Ordering::Relaxed) };
        self.reservations.invalidate_range(addr, 1);
        Ok(())
    }

    #[inline]
    pub fn write_u16(&self, addr: u32, val: u16) -> Result<(), MemoryError> {
        if (addr & 0xFFFF) <= 0xFFFE {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let b = val.to_be_bytes();
            let p = unsafe { self.base.add(addr as usize) };
            unsafe {
                (*p.cast::<AtomicU8>()).store(b[0], Ordering::Relaxed);
                (*p.add(1).cast::<AtomicU8>()).store(b[1], Ordering::Relaxed);
            }
            self.reservations.invalidate_range(addr, 2);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_be_bytes())
    }

    #[inline]
    pub fn write_u32(&self, addr: u32, val: u32) -> Result<(), MemoryError> {
        if (addr & 0xFFFF) <= 0xFFFC {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let p = unsafe { self.base.add(addr as usize) };
            if (addr & 3) == 0 {
                unsafe { (*p.cast::<AtomicU32>()).store(val.to_be(), Ordering::Relaxed) };
            } else {
                let b = val.to_be_bytes();
                unsafe {
                    (*p.cast::<AtomicU8>()).store(b[0], Ordering::Relaxed);
                    (*p.add(1).cast::<AtomicU8>()).store(b[1], Ordering::Relaxed);
                    (*p.add(2).cast::<AtomicU8>()).store(b[2], Ordering::Relaxed);
                    (*p.add(3).cast::<AtomicU8>()).store(b[3], Ordering::Relaxed);
                }
            }
            self.reservations.invalidate_range(addr, 4);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_be_bytes())
    }

    #[inline]
    pub fn write_u64(&self, addr: u32, val: u64) -> Result<(), MemoryError> {
        if (addr & 0xFFFF) <= 0xFFF8 {
            let held = BATCH_READ_LOCK_DEPTH.with(Cell::get) > 0;
            let _guard = if held { None } else { Some(self.map_lock.read().unwrap()) };
            if self.pages[(addr >> 16) as usize].load(Ordering::Relaxed) == 0 {
                return Err(MemoryError::Unmapped(addr));
            }
            let p = unsafe { self.base.add(addr as usize) };
            if (addr & 7) == 0 {
                unsafe { (*p.cast::<AtomicU64>()).store(val.to_be(), Ordering::Relaxed) };
            } else {
                let b = val.to_be_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    unsafe { (*p.add(i).cast::<AtomicU8>()).store(byte, Ordering::Relaxed) };
                }
            }
            self.reservations.invalidate_range(addr, 8);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_be_bytes())
    }

    #[inline]
    pub fn clear_reservation(&self, thread_id: u32) {
        self.reservations.clear_thread(thread_id);
    }

    pub fn reserve_line(&self, thread_id: u32, addr: u32) -> Result<u32, MemoryError> {
        if (addr & 3) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: 4 });
        }
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, 4)?;
        // Register reservation BEFORE loading so any concurrent write invalidates it.
        self.reservations.reserve(thread_id, addr);
        fence(Ordering::SeqCst);
        let src = unsafe { slice::from_raw_parts(self.base.add(addr as usize).cast::<AtomicU8>(), 4) };
        let bytes = [
            src[0].load(Ordering::Relaxed),
            src[1].load(Ordering::Relaxed),
            src[2].load(Ordering::Relaxed),
            src[3].load(Ordering::Relaxed),
        ];
        Ok(u32::from_be_bytes(bytes))
    }

    pub fn store_conditional_u32(
        &self,
        thread_id: u32,
        addr: u32,
        val: u32,
    ) -> Result<bool, MemoryError> {
        if (addr & 3) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: 4 });
        }
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, 4)?;
        let bytes = val.to_be_bytes();
        let succeeded = self.reservations.try_commit(thread_id, addr, || {
            let dst = unsafe {
                slice::from_raw_parts(self.base.add(addr as usize).cast::<AtomicU8>(), 4)
            };
            for (dst_b, &src_b) in dst.iter().zip(bytes.iter()) {
                dst_b.store(src_b, Ordering::Relaxed);
            }
        });
        Ok(succeeded)
    }

    pub fn reserve_line_u64(&self, thread_id: u32, addr: u32) -> Result<u64, MemoryError> {
        if (addr & 7) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: 8 });
        }
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, 8)?;
        self.reservations.reserve(thread_id, addr);
        fence(Ordering::SeqCst);
        let src =
            unsafe { slice::from_raw_parts(self.base.add(addr as usize).cast::<AtomicU8>(), 8) };
        let mut bytes = [0u8; 8];
        for (dst_b, src_b) in bytes.iter_mut().zip(src.iter()) {
            *dst_b = src_b.load(Ordering::Relaxed);
        }
        Ok(u64::from_be_bytes(bytes))
    }

    pub fn store_conditional_u64(
        &self,
        thread_id: u32,
        addr: u32,
        val: u64,
    ) -> Result<bool, MemoryError> {
        if (addr & 7) != 0 {
            return Err(MemoryError::InvalidRange { addr, len: 8 });
        }
        let _guard = self.map_lock.read().unwrap();
        self.check_range(addr, 8)?;
        let bytes = val.to_be_bytes();
        let succeeded = self.reservations.try_commit(thread_id, addr, || {
            let dst = unsafe {
                slice::from_raw_parts(self.base.add(addr as usize).cast::<AtomicU8>(), 8)
            };
            for (dst_b, &src_b) in dst.iter().zip(bytes.iter()) {
                dst_b.store(src_b, Ordering::Relaxed);
            }
        });
        Ok(succeeded)
    }

    /// Atomically reserves a 128-byte cache line and loads all 128 bytes (SPU MFC `GETLLAR`).
    pub fn reserve_line_128(
        &self,
        thread_id: u32,
        addr: u32,
        out: &mut [u8; 128],
    ) -> Result<(), MemoryError> {
        let aligned = addr & !0x7F;
        let _guard = self.map_lock.read().unwrap();
        self.check_range(aligned, 128)?;
        self.reservations.reserve(thread_id, aligned);
        fence(Ordering::SeqCst);
        let src = unsafe {
            slice::from_raw_parts(self.base.add(aligned as usize).cast::<AtomicU8>(), 128)
        };
        for (dst_b, src_b) in out.iter_mut().zip(src.iter()) {
            *dst_b = src_b.load(Ordering::Relaxed);
        }
        Ok(())
    }

    /// Atomically commits all 128 bytes if `thread_id`'s reservation on `addr & !0x7F` is still valid (SPU MFC `PUTLLC`).
    pub fn store_conditional_128(
        &self,
        thread_id: u32,
        addr: u32,
        data: &[u8; 128],
    ) -> Result<bool, MemoryError> {
        let aligned = addr & !0x7F;
        let _guard = self.map_lock.read().unwrap();
        self.check_range(aligned, 128)?;
        let succeeded = self.reservations.try_commit(thread_id, aligned, || {
            let dst = unsafe {
                slice::from_raw_parts(self.base.add(aligned as usize).cast::<AtomicU8>(), 128)
            };
            for (dst_b, &src_b) in dst.iter().zip(data.iter()) {
                dst_b.store(src_b, Ordering::Relaxed);
            }
        });
        Ok(succeeded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unmapped_access_returns_error() {
        let mem = MemoryBus::new().unwrap();
        assert!(matches!(
            mem.read_u32(0x1000_0000),
            Err(MemoryError::Unmapped(0x1000_0000))
        ));
        assert!(matches!(
            mem.write_u32(0x1000_0000, 0xDEAD_BEEF),
            Err(MemoryError::Unmapped(0x1000_0000))
        ));
    }

    #[test]
    fn test_cross_page_unmapped_and_big_endian() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0000, 0x1234_5678).unwrap();
        let mut raw = [0u8; 4];
        mem.read_bytes(0x2000_0000, &mut raw).unwrap();
        assert_eq!(raw, [0x12, 0x34, 0x56, 0x78]);
        assert_eq!(mem.read_u32(0x2000_0000).unwrap(), 0x1234_5678);

        let boundary = 0x2000_0000 + PAGE_SIZE - 2;
        mem.write_u16(boundary, 0xAAAA).unwrap();
        assert!(matches!(
            mem.write_u32(boundary, 0x1122_3344),
            Err(MemoryError::Unmapped(_))
        ));
        assert_eq!(mem.read_u16(boundary).unwrap(), 0xAAAA);
        assert!(matches!(
            mem.read_u32(boundary),
            Err(MemoryError::Unmapped(_))
        ));
    }

    #[test]
    fn test_ll_sc_reservation_and_invalidation() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        mem.write_u32(0x2000_0080, 42).unwrap();

        let v = mem.reserve_line(1, 0x2000_0080).unwrap();
        assert_eq!(v, 42);
        mem.write_u32(0x2000_0084, 99).unwrap();
        assert!(!mem.store_conditional_u32(1, 0x2000_0080, 43).unwrap());
        assert_eq!(mem.read_u32(0x2000_0080).unwrap(), 42);

        assert_eq!(mem.reserve_line(1, 0x2000_0080).unwrap(), 42);
        assert!(mem.store_conditional_u32(1, 0x2000_0080, 43).unwrap());
        assert_eq!(mem.read_u32(0x2000_0080).unwrap(), 43);
    }

    #[test]
    fn test_ll_sc_rejects_unaligned_address() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x2000_0000, PAGE_SIZE).unwrap();
        assert!(matches!(
            mem.reserve_line(1, 0x2000_007E),
            Err(MemoryError::InvalidRange { addr: 0x2000_007E, len: 4 })
        ));
        assert!(matches!(
            mem.store_conditional_u32(1, 0x2000_007E, 1),
            Err(MemoryError::InvalidRange { addr: 0x2000_007E, len: 4 })
        ));
    }

    #[test]
    fn test_concurrent_read_write_and_unmap_is_safe() {
        use std::sync::Arc;
        use std::thread;

        let mem = Arc::new(MemoryBus::new().unwrap());
        let reader_mem = Arc::clone(&mem);
        let handle = thread::spawn(move || {
            for i in 0..2000u32 {
                let _ = reader_mem.write_u32(0x2000_0000, i);
                let _ = reader_mem.read_u32(0x2000_0000);
            }
        });
        for _ in 0..200 {
            let _ = mem.map_region(0x2000_0000, PAGE_SIZE);
            let _ = mem.unmap_region(0x2000_0000, PAGE_SIZE);
        }
        handle.join().unwrap();
    }
}
