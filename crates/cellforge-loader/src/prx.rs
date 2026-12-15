//! PS3 PRX/SPRX dynamic relocations and NID import table linking.

use cellforge_memory::{MemoryBus, MemoryError};

pub const PT_PROC_PRXPARAM: u32 = 0x6000_0002;
pub const ET_SCE_PPURELEXEC: u16 = 0xFFA4;

// Standard ELF64 PowerPC64 relocation types used by PS3 PRX/SPRX
pub const R_PPC64_ADDR32: u32 = 1;
pub const R_PPC64_ADDR16_LO: u32 = 4;
pub const R_PPC64_ADDR16_HI: u32 = 5;
pub const R_PPC64_ADDR16_HA: u32 = 6;
pub const R_PPC64_REL24: u32 = 10;
pub const R_PPC64_ADDR64: u32 = 38;

#[derive(Debug, Clone)]
pub struct PrxImportFunction {
    pub nid: u32,
    /// Guest address of the 32-bit pointer slot in `fstub_table` (`fstub_table + i*4`)
    pub fstub_slot_addr: u32,
    /// Initial value read from `fstub_table[i]`
    pub stub_addr: u32,
}

#[derive(Debug, Clone)]
pub struct PrxImportModule {
    pub name: String,
    pub functions: Vec<PrxImportFunction>,
}

#[derive(Debug, Clone, Default)]
pub struct LinkReport {
    pub resolved: usize,
    pub unresolved: Vec<(String, u32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct Ppc64Reloc {
    pub target_addr: u32,
    pub reloc_type: u32,
    pub symbol_value: u64,
    pub addend: i64,
}

fn read_cstring(mem: &MemoryBus, addr: u32, max_len: usize) -> Result<String, MemoryError> {
    let mut bytes = Vec::new();
    for i in 0..max_len {
        let b = mem.read_u8(addr.wrapping_add(i as u32))?;
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Parses a contiguous range of PS3 `sys_prx_stub_library_info` entries (44 bytes each) in guest memory.
pub fn parse_prx_imports(
    mem: &MemoryBus,
    table_start: u32,
    table_end: u32,
) -> Result<Vec<PrxImportModule>, MemoryError> {
    let mut modules = Vec::new();
    let mut cursor = table_start;
    while cursor < table_end {
        let entry_size = u32::from(mem.read_u8(cursor)?);
        if entry_size < 44 || cursor.saturating_add(entry_size) > table_end {
            break;
        }
        let num_func = usize::from(mem.read_u16(cursor + 6)?);
        let name_addr = mem.read_u32(cursor + 16)?;
        let fnid_table = mem.read_u32(cursor + 20)?;
        let fstub_table = mem.read_u32(cursor + 24)?;

        let name = if name_addr != 0 {
            read_cstring(mem, name_addr, 128)?
        } else {
            String::new()
        };

        let mut functions = Vec::with_capacity(num_func);
        for i in 0..num_func {
            let off = (i as u32) * 4;
            let nid_addr = fnid_table
                .checked_add(off)
                .ok_or(MemoryError::InvalidRange { addr: fnid_table, len: 4 })?;
            let fstub_slot_addr = fstub_table
                .checked_add(off)
                .ok_or(MemoryError::InvalidRange { addr: fstub_table, len: 4 })?;
            let nid = mem.read_u32(nid_addr)?;
            let stub_addr = mem.read_u32(fstub_slot_addr)?;
            functions.push(PrxImportFunction {
                nid,
                fstub_slot_addr,
                stub_addr,
            });
        }
        modules.push(PrxImportModule { name, functions });
        cursor = cursor.wrapping_add(entry_size);
    }
    Ok(modules)
}

/// Patches each imported function's `fstub_table` slot (`fstub_slot_addr`) with the resolved
/// 32-bit HLE target/OPD pointer so `.sceStub.text` trampolines remain intact and dispatch to HLE.
pub fn link_prx_imports<F>(
    mem: &MemoryBus,
    imports: &[PrxImportModule],
    resolver: F,
) -> Result<LinkReport, MemoryError>
where
    F: Fn(&str, u32) -> Option<u32>,
{
    let mut report = LinkReport::default();
    for module in imports {
        for func in &module.functions {
            if let Some(hle_addr) = resolver(&module.name, func.nid) {
                mem.write_u32(func.fstub_slot_addr, hle_addr)?;
                report.resolved += 1;
            } else {
                report.unresolved.push((module.name.clone(), func.nid));
            }
        }
    }
    Ok(report)
}

/// Applies ELF64 PowerPC64 relocations in guest memory.
pub fn apply_ppc64_relocations(mem: &MemoryBus, relocs: &[Ppc64Reloc]) -> Result<(), MemoryError> {
    for r in relocs {
        let s_plus_a = r.symbol_value.wrapping_add(r.addend as u64);
        match r.reloc_type {
            R_PPC64_ADDR32 => {
                mem.write_u32(r.target_addr, s_plus_a as u32)?;
            }
            R_PPC64_ADDR64 => {
                mem.write_u64(r.target_addr, s_plus_a)?;
            }
            R_PPC64_ADDR16_LO => {
                mem.write_u16(r.target_addr, (s_plus_a & 0xFFFF) as u16)?;
            }
            R_PPC64_ADDR16_HI => {
                mem.write_u16(r.target_addr, ((s_plus_a >> 16) & 0xFFFF) as u16)?;
            }
            R_PPC64_ADDR16_HA => {
                let ha = ((s_plus_a.wrapping_add(0x8000)) >> 16) & 0xFFFF;
                mem.write_u16(r.target_addr, ha as u16)?;
            }
            R_PPC64_REL24 => {
                let delta = (s_plus_a as i64).wrapping_sub(i64::from(r.target_addr));
                if (delta & 3) != 0 || !(-0x0200_0000..=0x01FF_FFFC).contains(&delta) {
                    return Err(MemoryError::InvalidRange {
                        addr: r.target_addr,
                        len: 4,
                    });
                }
                let orig = mem.read_u32(r.target_addr)?;
                let patched = (orig & 0xFC00_0003) | ((delta as u32) & 0x03FF_FFFC);
                mem.write_u32(r.target_addr, patched)?;
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::PAGE_SIZE;

    #[test]
    fn test_prx_import_table_links_nids_to_hle_stubs() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x0002_0000, PAGE_SIZE).unwrap();

        // Build 1 sys_prx_stub_library_info (44 bytes) at 0x0002_0000
        let name_addr = 0x0002_0100;
        let fnid_table = 0x0002_0120;
        let fstub_table = 0x0002_0140;
        let opd0 = 0x0002_0200;
        let opd1 = 0x0002_0210;

        mem.write_u8(0x0002_0000, 44).unwrap(); // size
        mem.write_u16(0x0002_0006, 2).unwrap(); // num_func = 2
        mem.write_u32(0x0002_0010, name_addr).unwrap();
        mem.write_u32(0x0002_0014, fnid_table).unwrap();
        mem.write_u32(0x0002_0018, fstub_table).unwrap();

        mem.write_bytes(name_addr, b"cellGcmSys\0").unwrap();
        mem.write_u32(fnid_table, 0xDC09_357E).unwrap(); // cellGcmSetFlip
        mem.write_u32(fnid_table + 4, 0xDEAD_BEEF).unwrap(); // unknown NID
        mem.write_u32(fstub_table, opd0).unwrap();
        mem.write_u32(fstub_table + 4, opd1).unwrap();

        let imports = parse_prx_imports(&mem, 0x0002_0000, 0x0002_002C).unwrap();
        assert_eq!(imports.len(), 1);
        assert_eq!(imports[0].name, "cellGcmSys");

        let report = link_prx_imports(&mem, &imports, |m, nid| {
            if m == "cellGcmSys" && nid == 0xDC09_357E {
                Some(0x0F00_00C0)
            } else {
                None
            }
        })
        .unwrap();

        assert_eq!(report.resolved, 1);
        assert_eq!(report.unresolved, vec![("cellGcmSys".to_owned(), 0xDEAD_BEEF)]);
        // fstub_table[0] patched with resolved 32-bit HLE pointer without touching opd0/trampoline code
        assert_eq!(mem.read_u32(fstub_table).unwrap(), 0x0F00_00C0);
    }

    #[test]
    fn test_prx_relocations_patch_addr32_and_ha_lo() {
        let mem = MemoryBus::new().unwrap();
        mem.map_region(0x0002_0000, PAGE_SIZE).unwrap();
        // Symbol at 0x0002_8004 (bit 15 = 1 => HA must round up to 0x0003, LO = 0x8004)
        let relocs = [
            Ppc64Reloc {
                target_addr: 0x0002_0000,
                reloc_type: R_PPC64_ADDR32,
                symbol_value: 0x0002_8000,
                addend: 4,
            },
            Ppc64Reloc {
                target_addr: 0x0002_0006,
                reloc_type: R_PPC64_ADDR16_HA,
                symbol_value: 0x0002_8000,
                addend: 4,
            },
            Ppc64Reloc {
                target_addr: 0x0002_000A,
                reloc_type: R_PPC64_ADDR16_LO,
                symbol_value: 0x0002_8000,
                addend: 4,
            },
        ];
        apply_ppc64_relocations(&mem, &relocs).unwrap();
        assert_eq!(mem.read_u32(0x0002_0000).unwrap(), 0x0002_8004);
        assert_eq!(mem.read_u16(0x0002_0006).unwrap(), 0x0003);
        assert_eq!(mem.read_u16(0x0002_000A).unwrap(), 0x8004);
    }
}
