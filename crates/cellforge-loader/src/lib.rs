pub mod test_elf;

use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE};
use thiserror::Error;

const ELF64_HEADER_SIZE: usize = 64;
const EM_PPC64: u16 = 21;
const PT_LOAD: u32 = 1;

#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("invalid ELF magic")]
    InvalidMagic,
    #[error("not a 64-bit big-endian ELF")]
    NotElf64BigEndian,
    #[error("unsupported ELF machine: {0} (expected EM_PPC64 = 21)")]
    UnsupportedMachine(u16),
    #[error("truncated ELF file")]
    TruncatedFile,
    #[error("invalid ELF segment")]
    InvalidSegment,
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
}

#[derive(Debug, Clone)]
pub struct LoadedSegment {
    pub vaddr: u32,
    pub mem_size: u32,
    pub file_size: u32,
    pub flags: u32,
}

#[derive(Debug, Clone)]
pub struct LoadedImage {
    pub entry_pc: u64,
    pub entry_toc: u64,
    pub segments: Vec<LoadedSegment>,
}

fn read_be_u16(bytes: &[u8], off: usize) -> Result<u16, LoaderError> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or(LoaderError::TruncatedFile)?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(bytes: &[u8], off: usize) -> Result<u32, LoaderError> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or(LoaderError::TruncatedFile)?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_be_u64(bytes: &[u8], off: usize) -> Result<u64, LoaderError> {
    let slice = bytes
        .get(off..off + 8)
        .ok_or(LoaderError::TruncatedFile)?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn map_pages_covering(mem: &MemoryBus, vaddr: u32, mem_size: u32) -> Result<(), LoaderError> {
    if mem_size == 0 {
        return Ok(());
    }
    let start_page = vaddr & !(PAGE_SIZE - 1);
    let end = u64::from(vaddr)
        .checked_add(u64::from(mem_size))
        .ok_or(LoaderError::InvalidSegment)?;
    if end > (1u64 << 32) {
        return Err(LoaderError::InvalidSegment);
    }
    let end_aligned = ((end + u64::from(PAGE_SIZE) - 1) / u64::from(PAGE_SIZE)) * u64::from(PAGE_SIZE);
    let mut cur = u64::from(start_page);
    while cur < end_aligned {
        let page_addr = cur as u32;
        if !mem.is_mapped(page_addr, PAGE_SIZE) {
            mem.map_region(page_addr, PAGE_SIZE)?;
        }
        cur += u64::from(PAGE_SIZE);
    }
    Ok(())
}

pub fn load_elf64(bytes: &[u8], mem: &MemoryBus) -> Result<LoadedImage, LoaderError> {
    if bytes.len() < ELF64_HEADER_SIZE {
        return Err(LoaderError::TruncatedFile);
    }
    if &bytes[0..4] != b"\x7FELF" {
        return Err(LoaderError::InvalidMagic);
    }
    if bytes[4] != 2 || bytes[5] != 2 {
        return Err(LoaderError::NotElf64BigEndian);
    }
    let machine = read_be_u16(bytes, 18)?;
    if machine != EM_PPC64 {
        return Err(LoaderError::UnsupportedMachine(machine));
    }

    let e_entry = read_be_u64(bytes, 24)?;
    let e_phoff = read_be_u64(bytes, 32)? as usize;
    let e_phentsize = read_be_u16(bytes, 54)? as usize;
    let e_phnum = read_be_u16(bytes, 56)? as usize;

    if e_phnum == 0 || e_phentsize < 56 {
        return Err(LoaderError::InvalidSegment);
    }

    let mut segments = Vec::new();
    for i in 0..e_phnum {
        let ph_off = e_phoff
            .checked_add(i.checked_mul(e_phentsize).ok_or(LoaderError::InvalidSegment)?)
            .ok_or(LoaderError::InvalidSegment)?;
        if ph_off.checked_add(56).ok_or(LoaderError::TruncatedFile)? > bytes.len() {
            return Err(LoaderError::TruncatedFile);
        }

        let p_type = read_be_u32(bytes, ph_off)?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_flags = read_be_u32(bytes, ph_off + 4)?;
        let p_offset = read_be_u64(bytes, ph_off + 8)?;
        let p_vaddr = read_be_u64(bytes, ph_off + 16)?;
        let p_filesz = read_be_u64(bytes, ph_off + 32)?;
        let p_memsz = read_be_u64(bytes, ph_off + 40)?;

        if p_filesz > p_memsz || p_vaddr > u64::from(u32::MAX) || p_memsz > u64::from(u32::MAX) {
            return Err(LoaderError::InvalidSegment);
        }
        let vaddr = p_vaddr as u32;
        let mem_size = p_memsz as u32;
        let file_size = p_filesz as u32;

        let file_start = usize::try_from(p_offset).map_err(|_| LoaderError::InvalidSegment)?;
        let file_end = file_start
            .checked_add(file_size as usize)
            .ok_or(LoaderError::InvalidSegment)?;
        if file_end > bytes.len() {
            return Err(LoaderError::TruncatedFile);
        }

        map_pages_covering(mem, vaddr, mem_size)?;
        if file_size > 0 {
            mem.write_bytes(vaddr, &bytes[file_start..file_end])?;
        }
        if mem_size > file_size {
            let bss_len = (mem_size - file_size) as usize;
            let zeros = vec![0u8; bss_len];
            mem.write_bytes(vaddr.wrapping_add(file_size), &zeros)?;
        }

        segments.push(LoadedSegment {
            vaddr,
            mem_size,
            file_size,
            flags: p_flags,
        });
    }

    if segments.is_empty() {
        return Err(LoaderError::InvalidSegment);
    }

    let opd_addr = u32::try_from(e_entry).map_err(|_| LoaderError::InvalidSegment)?;
    let entry_pc = mem.read_u64(opd_addr)?;
    let entry_toc = mem.read_u64(opd_addr.wrapping_add(8))?;

    Ok(LoadedImage {
        entry_pc,
        entry_toc,
        segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::MemoryBus;

    #[test]
    fn test_loads_synthetic_ppc64_elf_and_resolves_opd() {
        let mem = MemoryBus::new().unwrap();
        let elf = test_elf::build_hello_world_elf();
        let img = load_elf64(&elf, &mem).unwrap();
        assert!(img.entry_pc >= 0x0001_0000);
        assert!(!img.segments.is_empty());
        let first_insn = mem.read_u32(img.entry_pc as u32).unwrap();
        assert_ne!(first_insn, 0);
    }

    #[test]
    fn test_rejects_malformed_and_non_ppc64_elf() {
        let mem = MemoryBus::new().unwrap();
        assert!(matches!(
            load_elf64(&[0x7F, b'E', b'L'], &mem),
            Err(LoaderError::TruncatedFile)
        ));
        assert!(matches!(
            load_elf64(&[0u8; 64], &mem),
            Err(LoaderError::InvalidMagic)
        ));

        let mut le_elf = [0u8; 64];
        le_elf[0..4].copy_from_slice(b"\x7FELF");
        le_elf[4] = 2;
        le_elf[5] = 1;
        assert!(matches!(
            load_elf64(&le_elf, &mem),
            Err(LoaderError::NotElf64BigEndian)
        ));

        let mut x86_elf = [0u8; 64];
        x86_elf[0..4].copy_from_slice(b"\x7FELF");
        x86_elf[4] = 2;
        x86_elf[5] = 2;
        x86_elf[18..20].copy_from_slice(&62u16.to_be_bytes());
        assert!(matches!(
            load_elf64(&x86_elf, &mem),
            Err(LoaderError::UnsupportedMachine(62))
        ));
    }
}
