pub mod prx;
pub mod test_elf;

use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE};
use thiserror::Error;

const ELF64_HEADER_SIZE: usize = 64;
const EM_PPC64: u16 = 21;
const PT_LOAD: u32 = 1;
const PT_TLS: u32 = 7;
const PT_PROC_PARAM: u32 = 0x6000_0001;
const PT_PROC_PRXPARAM: u32 = 0x6000_0002;

#[derive(Debug, Error)]
pub enum LoaderError {
    #[error("invalid ELF magic")]
    InvalidMagic,
    #[error("encrypted PS3 SELF container ('SCE\\0') detected — please provide a decrypted EBOOT.ELF in USRDIR/")]
    EncryptedSelf,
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

#[derive(Debug, Clone, Copy)]
pub struct TlsSegment {
    pub vaddr: u32,
    pub file_size: u32,
    pub mem_size: u32,
}

#[derive(Debug, Clone)]
pub struct LoadedImage {
    pub entry_pc: u64,
    pub entry_toc: u64,
    pub segments: Vec<LoadedSegment>,
    pub tls: Option<TlsSegment>,
    pub imports: Vec<prx::PrxImportModule>,
    pub malloc_pagesize: u32,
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
    if &bytes[0..4] == b"SCE\0" {
        return Err(LoaderError::EncryptedSelf);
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
    let mut tls: Option<TlsSegment> = None;
    let mut prx_param_vaddr: Option<u32> = None;
    let mut malloc_pagesize: u32 = 0x0010_0000;
    for i in 0..e_phnum {
        let ph_off = e_phoff
            .checked_add(i.checked_mul(e_phentsize).ok_or(LoaderError::InvalidSegment)?)
            .ok_or(LoaderError::InvalidSegment)?;
        if ph_off.checked_add(56).ok_or(LoaderError::TruncatedFile)? > bytes.len() {
            return Err(LoaderError::TruncatedFile);
        }

        let p_type = read_be_u32(bytes, ph_off)?;
        if p_type == PT_TLS {
            let p_vaddr = read_be_u64(bytes, ph_off + 16)?;
            let p_filesz = read_be_u64(bytes, ph_off + 32)?;
            let p_memsz = read_be_u64(bytes, ph_off + 40)?;
            if p_vaddr <= u64::from(u32::MAX) && p_memsz <= u64::from(u32::MAX) {
                tls = Some(TlsSegment {
                    vaddr: p_vaddr as u32,
                    file_size: p_filesz as u32,
                    mem_size: p_memsz as u32,
                });
            }
            continue;
        }
        if p_type == PT_PROC_PARAM {
            let p_offset = read_be_u64(bytes, ph_off + 8)? as usize;
            let p_filesz = read_be_u64(bytes, ph_off + 32)? as usize;
            if p_filesz >= 0x1C && p_offset + 0x1C <= bytes.len() {
                let mps = read_be_u32(bytes, p_offset + 0x18)?;
                if mps != 0 {
                    malloc_pagesize = mps;
                }
            }
            continue;
        }
        if p_type == PT_PROC_PRXPARAM {
            let p_vaddr = read_be_u64(bytes, ph_off + 16)?;
            if p_vaddr <= u64::from(u32::MAX) {
                prx_param_vaddr = Some(p_vaddr as u32);
            }
            continue;
        }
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
            const ZERO_CHUNK: [u8; 65536] = [0u8; 65536];
            let mut remaining = (mem_size - file_size) as usize;
            let mut cursor = vaddr.wrapping_add(file_size);
            while remaining > 0 {
                let step = remaining.min(ZERO_CHUNK.len());
                mem.write_bytes(cursor, &ZERO_CHUNK[..step])?;
                cursor = cursor.wrapping_add(step as u32);
                remaining -= step;
            }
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
    let mut opd_buf = [0u8; 16];
    mem.read_bytes(opd_addr, &mut opd_buf)?;
    let w0 = u32::from_be_bytes(opd_buf[0..4].try_into().unwrap());
    let w1 = u32::from_be_bytes(opd_buf[4..8].try_into().unwrap());
    // Real PS3 PPC64 ELFs use 32-bit OPD `{ u32 entry_pc, u32 entry_toc }`;
    // if w0 == 0, fall back to 64-bit OPD `{ u64 entry_pc, u64 entry_toc }`.
    let (entry_pc, entry_toc) = if w0 != 0 {
        (u64::from(w0), u64::from(w1))
    } else {
        (
            u64::from_be_bytes(opd_buf[0..8].try_into().unwrap()),
            u64::from_be_bytes(opd_buf[8..16].try_into().unwrap()),
        )
    };

    // Parse PS3 sys_process_prx_info_t (PT_PROC_PRXPARAM) if present:
    // libstub_start @ +0x18, libstub_end @ +0x1C
    let mut imports = Vec::new();
    if let Some(pp) = prx_param_vaddr {
        if let (Ok(stub_start), Ok(stub_end)) = (mem.read_u32(pp + 0x18), mem.read_u32(pp + 0x1C)) {
            if stub_start != 0 && stub_end > stub_start {
                if let Ok(parsed) = prx::parse_prx_imports(mem, stub_start, stub_end) {
                    imports = parsed;
                }
            }
        }
    }

    Ok(LoadedImage {
        entry_pc,
        entry_toc,
        segments,
        tls,
        imports,
        malloc_pagesize,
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

    #[test]
    fn test_opd_at_end_of_4gb_does_not_wrap() {
        let mem = MemoryBus::new().unwrap();
        // Map page 0 so wraparound to 0x0000_0000 would silently succeed if buggy
        mem.map_region(0x0000_0000, PAGE_SIZE).unwrap();
        let mut elf = test_elf::build_ppc64_elf(0xFFFF_0000, &[0x4400_0002], &[]);
        // Overwrite e_entry (offset 24..32) to 0xFFFF_FFF8 (would wrap +8 -> 0x0000_0000)
        elf[24..32].copy_from_slice(&0xFFFF_FFF8u64.to_be_bytes());
        assert!(load_elf64(&elf, &mem).is_err());
    }

    #[test]
    fn test_large_bss_segment_uses_chunked_zeroing() {
        let mem = MemoryBus::new().unwrap();
        let mut elf = test_elf::build_ppc64_elf(0x0001_0000, &[0x4400_0002], &[]);
        // Expand p_memsz (phdr at offset 64, p_memsz at +40 => bytes 104..112) to 4 MiB BSS
        let large_memsz: u64 = 4 * 1024 * 1024;
        elf[104..112].copy_from_slice(&large_memsz.to_be_bytes());
        let img = load_elf64(&elf, &mem).unwrap();
        assert_eq!(img.segments[0].mem_size, large_memsz as u32);
        assert_eq!(mem.read_u32(0x0001_0000 + 2 * 1024 * 1024).unwrap(), 0);
    }
}
