use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use cellforge_memory::MemoryBus;

use crate::{CELL_EACCES, CELL_EBADF, CELL_EFAULT, CELL_EINVAL, CELL_ENOENT, CELL_OK};

// PS3 cellFs open flags (POSIX octal values)
pub const CELL_FS_O_RDONLY: u32 = 0o0000;
pub const CELL_FS_O_WRONLY: u32 = 0o0001;
pub const CELL_FS_O_RDWR: u32 = 0o0002;
pub const CELL_FS_O_ACCMODE: u32 = 0o0003;
pub const CELL_FS_O_CREAT: u32 = 0o0100; // 0x0040
pub const CELL_FS_O_TRUNC: u32 = 0o1000; // 0x0200
pub const CELL_FS_O_APPEND: u32 = 0o2000; // 0x0400

pub const CELL_FS_SEEK_SET: u32 = 0;
pub const CELL_FS_SEEK_CUR: u32 = 1;
pub const CELL_FS_SEEK_END: u32 = 2;

pub struct VfsMountTable {
    mounts: Vec<(String, PathBuf)>,
    fds: HashMap<u32, File>,
    next_fd: u32,
}

impl Default for VfsMountTable {
    fn default() -> Self {
        Self::new()
    }
}

impl VfsMountTable {
    pub fn new() -> Self {
        Self {
            mounts: Vec::new(),
            fds: HashMap::new(),
            next_fd: 3, // 0/1/2 reserved for stdin/stdout/stderr
        }
    }

    pub fn mount(&mut self, guest_prefix: &str, host_root: PathBuf) {
        let prefix = guest_prefix.trim_end_matches('/').to_owned();
        if let Some((_, existing)) = self.mounts.iter_mut().find(|(p, _)| p == &prefix) {
            *existing = host_root;
        } else {
            self.mounts.push((prefix, host_root));
            // Longest prefix first so more specific mounts win
            self.mounts.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
    }

    pub fn resolve(&self, guest_path: &str) -> Result<PathBuf, u64> {
        if !guest_path.starts_with('/') {
            return Err(CELL_ENOENT);
        }
        let normalized = guest_path.replace('\\', "/");
        for (prefix, root) in &self.mounts {
            let rest = if normalized == *prefix {
                ""
            } else if let Some(r) = normalized.strip_prefix(&format!("{prefix}/")) {
                r
            } else {
                continue;
            };

            let mut rel_parts: Vec<&str> = Vec::new();
            for part in rest.split('/') {
                match part {
                    "" | "." => {}
                    ".." => {
                        if rel_parts.pop().is_none() {
                            // Attempted traversal above mount root!
                            return Err(CELL_EACCES);
                        }
                    }
                    other => {
                        if other.contains(':') || is_windows_reserved_device(other) {
                            return Err(CELL_EACCES);
                        }
                        rel_parts.push(other);
                    }
                }
            }
            let mut full = root.clone();
            for part in &rel_parts {
                full.push(part);
            }
            // Symlink/NTFS junction escape check against canonicalized host_root when root exists
            if let Ok(canon_root) = std::fs::canonicalize(root) {
                let mut probe = full.as_path();
                while !probe.exists() {
                    match probe.parent() {
                        Some(p) => probe = p,
                        None => break,
                    }
                }
                if let Ok(canon_probe) = std::fs::canonicalize(probe) {
                    if !canon_probe.starts_with(&canon_root) {
                        return Err(CELL_EACCES);
                    }
                }
            }
            return Ok(full);
        }
        Err(CELL_ENOENT)
    }

    pub fn has_fd(&self, fd: u32) -> bool {
        self.fds.contains_key(&fd)
    }

    pub fn open(&mut self, guest_path: &str, flags: u32) -> Result<u32, u64> {
        let host_path = self.resolve(guest_path)?;
        if self.mounts.iter().any(|(_, root)| root == &host_path) {
            return Err(CELL_EACCES);
        }
        let acc = flags & CELL_FS_O_ACCMODE;
        let read = acc == CELL_FS_O_RDONLY || acc == CELL_FS_O_RDWR;
        let write = acc == CELL_FS_O_WRONLY || acc == CELL_FS_O_RDWR;
        let create = (flags & CELL_FS_O_CREAT) != 0;
        let truncate = (flags & CELL_FS_O_TRUNC) != 0;
        let append = (flags & CELL_FS_O_APPEND) != 0;

        // Blu-ray disc mount (/dev_bdvd) is strictly read-only on PS3
        if (guest_path.starts_with("/dev_bdvd/") || guest_path == "/dev_bdvd")
            && (write || create || truncate || append)
        {
            return Err(CELL_EACCES);
        }

        if create {
            if let Some(parent) = host_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
        }

        let file = OpenOptions::new()
            .read(read)
            .write(write)
            .create(create)
            .truncate(truncate)
            .append(append)
            .open(&host_path)
            .map_err(|_| CELL_ENOENT)?;

        let fd = self.next_fd;
        self.next_fd = self.next_fd.wrapping_add(1).max(3);
        self.fds.insert(fd, file);
        Ok(fd)
    }

    pub fn read(&mut self, fd: u32, buf: &mut [u8]) -> Result<usize, u64> {
        let file = self.fds.get_mut(&fd).ok_or(CELL_EBADF)?;
        file.read(buf).map_err(|_| CELL_EINVAL)
    }

    pub fn write(&mut self, fd: u32, data: &[u8]) -> Result<usize, u64> {
        let file = self.fds.get_mut(&fd).ok_or(CELL_EBADF)?;
        file.write(data).map_err(|_| CELL_EINVAL)
    }

    pub fn ftruncate(&mut self, fd: u32, size: u64) -> Result<(), u64> {
        let file = self.fds.get_mut(&fd).ok_or(CELL_EBADF)?;
        file.set_len(size).map_err(|_| CELL_EINVAL)
    }

    pub fn fsync(&mut self, fd: u32) -> Result<(), u64> {
        let file = self.fds.get_mut(&fd).ok_or(CELL_EBADF)?;
        file.flush().map_err(|_| CELL_EINVAL)
    }

    pub fn lseek(&mut self, fd: u32, offset: i64, whence: u32) -> Result<u64, u64> {
        let file = self.fds.get_mut(&fd).ok_or(CELL_EBADF)?;
        let pos = match whence {
            CELL_FS_SEEK_SET => {
                if offset < 0 {
                    return Err(CELL_EINVAL);
                }
                SeekFrom::Start(offset as u64)
            }
            CELL_FS_SEEK_CUR => SeekFrom::Current(offset),
            CELL_FS_SEEK_END => SeekFrom::End(offset),
            _ => return Err(CELL_EINVAL),
        };
        file.seek(pos).map_err(|_| CELL_EINVAL)
    }

    pub fn close(&mut self, fd: u32) -> Result<(), u64> {
        self.fds.remove(&fd).map(|_| ()).ok_or(CELL_EBADF)
    }

    pub fn stat(&self, guest_path: &str) -> Result<(u32, u64), u64> {
        let host_path = self.resolve(guest_path)?;
        let meta = std::fs::metadata(&host_path).map_err(|_| CELL_ENOENT)?;
        let mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
        Ok((mode, meta.len()))
    }

    pub fn fstat(&self, fd: u32) -> Result<(u32, u64), u64> {
        let file = self.fds.get(&fd).ok_or(CELL_EBADF)?;
        let meta = file.metadata().map_err(|_| CELL_EBADF)?;
        let mode = if meta.is_dir() { 0o040755 } else { 0o100644 };
        Ok((mode, meta.len()))
    }
}

fn is_windows_reserved_device(component: &str) -> bool {
    let trimmed = component.trim_end_matches(['.', ' ']);
    let stem = trimmed.split('.').next().unwrap_or(trimmed);
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

pub fn read_guest_cstring(mem: &MemoryBus, ptr: u64, max_len: usize) -> Result<String, u64> {
    let addr = u32::try_from(ptr).map_err(|_| CELL_EFAULT)?;
    if addr == 0 {
        return Err(CELL_EFAULT);
    }
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = mem
            .read_u8(addr.checked_add(i as u32).ok_or(CELL_EFAULT)?)
            .map_err(|_| CELL_EFAULT)?;
        if b == 0 {
            return Ok(String::from_utf8_lossy(&bytes).into_owned());
        }
        bytes.push(b);
    }
    Err(CELL_EINVAL)
}

pub fn write_cell_fs_stat(mem: &MemoryBus, out_ptr: u64, mode: u32, size: u64) -> u64 {
    let Ok(addr) = u32::try_from(out_ptr) else {
        return CELL_EFAULT;
    };
    if addr == 0 || !mem.is_mapped(addr, 52) {
        return CELL_EFAULT;
    }
    // CellFsStat (52 bytes BE): mode(u32@0), uid(i32@4), gid(i32@8), atime(i64@12), mtime(i64@20), ctime(i64@28), size(u64@36), blksize(u64@44)
    let mut buf = [0u8; 52];
    buf[0..4].copy_from_slice(&mode.to_be_bytes());
    buf[36..44].copy_from_slice(&size.to_be_bytes());
    buf[44..52].copy_from_slice(&4096u64.to_be_bytes());
    if mem.write_bytes(addr, &buf).is_err() {
        return CELL_EFAULT;
    }
    CELL_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vfs_rejects_path_traversal() {
        let mut vfs = VfsMountTable::new();
        let root = std::env::temp_dir().join("cellforge_test_traversal");
        vfs.mount("/dev_hdd0", root.clone());

        assert_eq!(
            vfs.resolve("/dev_hdd0/../../Windows/win.ini"),
            Err(CELL_EACCES)
        );
        assert_eq!(
            vfs.resolve("/dev_hdd0/game/../../secret.txt"),
            Err(CELL_EACCES)
        );
        assert_eq!(
            vfs.resolve("/dev_hdd0/game/./save/../data.bin"),
            Ok(root.join("game").join("data.bin"))
        );
        assert_eq!(vfs.resolve("/dev_hdd0/CON"), Err(CELL_EACCES));
        assert_eq!(vfs.resolve("/dev_hdd0/nul.txt"), Err(CELL_EACCES));
        assert_eq!(CELL_FS_O_CREAT, 0x0040);
        assert_eq!(CELL_FS_O_TRUNC, 0x0200);
        assert_eq!(CELL_FS_O_APPEND, 0x0400);
    }

    #[test]
    fn test_vfs_open_write_seek_read_stat_close() {
        let root = std::env::temp_dir().join("cellforge_test_vfs_io");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut vfs = VfsMountTable::new();
        vfs.mount("/dev_hdd0", root.clone());

        let fd = vfs
            .open(
                "/dev_hdd0/test.txt",
                CELL_FS_O_RDWR | CELL_FS_O_CREAT | CELL_FS_O_TRUNC,
            )
            .unwrap();
        assert_eq!(vfs.write(fd, b"PS3 VFS OK").unwrap(), 10);
        assert_eq!(vfs.lseek(fd, 0, CELL_FS_SEEK_SET).unwrap(), 0);

        let mut buf = [0u8; 10];
        assert_eq!(vfs.read(fd, &mut buf).unwrap(), 10);
        assert_eq!(&buf, b"PS3 VFS OK");

        let (_mode, size) = vfs.stat("/dev_hdd0/test.txt").unwrap();
        assert_eq!(size, 10);

        vfs.close(fd).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
