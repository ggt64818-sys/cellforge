//! ELF64 (PS3 PPU) executable analyzer and function boundary discovery.

use std::collections::BTreeSet;

#[derive(Debug, Clone)]
pub struct FuncInfo {
    pub start: u32,
    pub end: u32,
}

#[derive(Debug)]
pub struct AnalyzedElf {
    pub text_start: u32,
    pub text_end: u32,
    pub code: Vec<u32>,
    pub funcs: Vec<FuncInfo>,
}

fn read_be_u16(d: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([d[off], d[off + 1]])
}
fn read_be_u32(d: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
fn read_be_u64(d: &[u8], off: usize) -> u64 {
    u64::from_be_bytes([
        d[off],
        d[off + 1],
        d[off + 2],
        d[off + 3],
        d[off + 4],
        d[off + 5],
        d[off + 6],
        d[off + 7],
    ])
}

#[derive(Clone, Copy)]
struct LoadSeg {
    offset: usize,
    vaddr: u32,
    filesz: usize,
    flags: u32,
}

pub fn analyze_elf(elf_bytes: &[u8]) -> Result<AnalyzedElf, String> {
    if elf_bytes.len() < 64 || &elf_bytes[0..4] != b"\x7fELF" {
        return Err("Not a valid ELF binary".to_owned());
    }
    if elf_bytes[4] != 2 || elf_bytes[5] != 2 {
        return Err("Expected ELF64 big-endian (PS3 PPU)".to_owned());
    }

    let e_entry = read_be_u64(elf_bytes, 24) as u32;
    let e_phoff = read_be_u64(elf_bytes, 32) as usize;
    let e_shoff = read_be_u64(elf_bytes, 40) as usize;
    let e_phentsize = read_be_u16(elf_bytes, 54) as usize;
    let e_phnum = read_be_u16(elf_bytes, 56) as usize;
    let e_shentsize = read_be_u16(elf_bytes, 58) as usize;
    let e_shnum = read_be_u16(elf_bytes, 60) as usize;

    let mut segs = Vec::new();
    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        if off + 48 > elf_bytes.len() {
            break;
        }
        let p_type = read_be_u32(elf_bytes, off);
        let p_flags = read_be_u32(elf_bytes, off + 4);
        let p_offset = read_be_u64(elf_bytes, off + 8) as usize;
        let p_vaddr = read_be_u64(elf_bytes, off + 16) as u32;
        let p_filesz = read_be_u64(elf_bytes, off + 32) as usize;
        if p_type == 1 && p_filesz > 0 {
            segs.push(LoadSeg {
                offset: p_offset,
                vaddr: p_vaddr,
                filesz: p_filesz,
                flags: p_flags,
            });
        }
    }

    let exec_seg = segs
        .iter()
        .copied()
        .find(|s| (s.flags & 1) != 0)
        .ok_or_else(|| "No executable PT_LOAD segment found".to_owned())?;

    let read_va_u32 = |va: u32| -> Option<u32> {
        for s in &segs {
            if va >= s.vaddr && ((va - s.vaddr) as usize) + 4 <= s.filesz {
                let fo = s.offset + (va - s.vaddr) as usize;
                if fo + 4 <= elf_bytes.len() {
                    return Some(read_be_u32(elf_bytes, fo));
                }
            }
        }
        None
    };

    // 1. Determine initial executable range from section headers (if present) or exec segment.
    let mut sh_exec_start = u32::MAX;
    let mut sh_exec_end = 0u32;
    if e_shoff != 0 && e_shnum > 0 && e_shentsize >= 64 {
        for i in 0..e_shnum {
            let off = e_shoff + i * e_shentsize;
            if off + 64 > elf_bytes.len() {
                break;
            }
            let sh_flags = read_be_u64(elf_bytes, off + 8);
            let sh_addr = read_be_u64(elf_bytes, off + 16) as u32;
            let sh_size = read_be_u64(elf_bytes, off + 32) as u32;
            if (sh_flags & 4) != 0 && sh_size > 0 && sh_addr >= exec_seg.vaddr {
                sh_exec_start = sh_exec_start.min(sh_addr);
                sh_exec_end = sh_exec_end.max(sh_addr.saturating_add(sh_size));
            }
        }
    }

    let seg_start = exec_seg.vaddr;
    let seg_end = exec_seg.vaddr + (exec_seg.filesz as u32 & !3);

    // 2. Discover function starts from entry OPD, data OPD table, and `bl` targets.
    let mut func_starts: BTreeSet<u32> = BTreeSet::new();
    let entry_pc = read_va_u32(e_entry).unwrap_or(0);
    let entry_toc = read_va_u32(e_entry.wrapping_add(4)).unwrap_or(0);
    if entry_pc >= seg_start && entry_pc < seg_end && (entry_pc & 3) == 0 {
        func_starts.insert(entry_pc);
    }

    // Scan data segments for OPD pairs `(fn_pc, entry_toc)`
    if entry_toc != 0 {
        for s in &segs {
            if (s.flags & 1) == 0 {
                let mut off = 0usize;
                while off + 8 <= s.filesz && s.offset + off + 8 <= elf_bytes.len() {
                    let w0 = read_be_u32(elf_bytes, s.offset + off);
                    let w1 = read_be_u32(elf_bytes, s.offset + off + 4);
                    if w1 == entry_toc && w0 >= seg_start && w0 < seg_end && (w0 & 3) == 0 {
                        func_starts.insert(w0);
                    }
                    off += 4;
                }
            }
        }
    }

    // Scan executable range for `bl` targets and `mflr r0` prologues
    let scan_start = if sh_exec_start < sh_exec_end { sh_exec_start } else { seg_start + 0x200 };
    let scan_end = if sh_exec_start < sh_exec_end { sh_exec_end } else { seg_end };

    // Estimate `.text` end for stripped ELFs: find the highest plausible `bl` target or OPD entry.
    let mut max_code_addr = func_starts.iter().next_back().copied().unwrap_or(scan_start);
    let mut pc = scan_start;
    while pc < scan_end {
        if let Some(insn) = read_va_u32(pc) {
            let op = (insn >> 26) & 0x3F;
            if op == 18 && (insn & 1) != 0 && (insn & 2) == 0 {
                // `bl target`
                let mut li = (insn & 0x03FF_FFFC) as i32;
                if (li & 0x0200_0000) != 0 {
                    li -= 0x0400_0000;
                }
                let target = pc.wrapping_add(li as u32);
                if target >= scan_start && target < scan_end && (target & 3) == 0 {
                    // Only accept targets that look like code (not 0x00000000)
                    if let Some(tw) = read_va_u32(target) {
                        if tw != 0 && tw != 0xFFFF_FFFF {
                            func_starts.insert(target);
                            if target > max_code_addr {
                                max_code_addr = target;
                            }
                        }
                    }
                }
            }
        }
        pc = pc.wrapping_add(4);
    }

    let text_start = if sh_exec_start < sh_exec_end {
        sh_exec_start & !3
    } else {
        func_starts.iter().next().copied().unwrap_or(seg_start) & !3
    };

    // For stripped ELFs, extend `max_code_addr` past the final function body (up to 4 KB or until 16 zeroes).
    let text_end = if sh_exec_start < sh_exec_end {
        (sh_exec_end + 3) & !3
    } else {
        let mut end = max_code_addr.saturating_add(4);
        let limit = (max_code_addr.saturating_add(0x2000)).min(seg_end);
        let mut zeros = 0u32;
        while end < limit {
            let w = read_va_u32(end).unwrap_or(0);
            if w == 0 {
                zeros += 1;
                if zeros >= 8 {
                    break;
                }
            } else {
                zeros = 0;
            }
            end += 4;
        }
        end & !3
    };

    // Also add `mflr r0` (0x7C0802A6) immediately following `blr` (0x4E800020) or `0` padding
    let mut prev_term = true;
    let mut p = text_start;
    while p < text_end {
        let w = read_va_u32(p).unwrap_or(0);
        if prev_term && (w == 0x7C08_02A6 || (w & 0xFFFF_0000) == 0xF821_0000) {
            func_starts.insert(p);
        }
        prev_term = w == 0x4E80_0020 || w == 0 || w == 0x6000_0000;
        p += 4;
    }

    // Build flat instruction vector for `[text_start, text_end)`
    let word_count = ((text_end - text_start) / 4) as usize;
    let mut code = Vec::with_capacity(word_count);
    for i in 0..word_count {
        let va = text_start + (i as u32) * 4;
        code.push(read_va_u32(va).unwrap_or(0));
    }

    // Build sorted function list within `[text_start, text_end)`
    let starts: Vec<u32> = func_starts
        .into_iter()
        .filter(|&a| a >= text_start && a < text_end)
        .collect();

    let mut funcs = Vec::with_capacity(starts.len());
    for (i, &start) in starts.iter().enumerate() {
        let raw_end = if i + 1 < starts.len() {
            starts[i + 1]
        } else {
            text_end
        };
        // Trim trailing zero padding from each function so we don't emit dead `0x00000000`
        let mut end = raw_end.min(start.saturating_add(0x20000)); // cap at 128 KB per fn
        while end > start + 4 {
            let idx = ((end - 4 - text_start) / 4) as usize;
            if code[idx] == 0 {
                end -= 4;
            } else {
                break;
            }
        }
        if end > start {
            funcs.push(FuncInfo { start, end });
        }
    }

    Ok(AnalyzedElf {
        text_start,
        text_end,
        code,
        funcs,
    })
}
