const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const OPD_SIZE: u32 = 16;

pub fn encode_addi(rt: u32, ra: u32, si: i16) -> u32 {
    (14 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | (si as u16 as u32)
}

pub fn encode_addis(rt: u32, ra: u32, si: i16) -> u32 {
    (15 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | (si as u16 as u32)
}

pub fn encode_ori(rs: u32, ra: u32, ui: u16) -> u32 {
    (24 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | u32::from(ui)
}

pub fn encode_lwz(rt: u32, ra: u32, d: i16) -> u32 {
    (32 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | (d as u16 as u32)
}

pub fn encode_stw(rs: u32, ra: u32, d: i16) -> u32 {
    (36 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | (d as u16 as u32)
}

pub fn encode_ld(rt: u32, ra: u32, ds: i16) -> u32 {
    (58 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | ((ds as u16 as u32) & 0xFFFC)
}

pub fn encode_std(rs: u32, ra: u32, ds: i16) -> u32 {
    (62 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | ((ds as u16 as u32) & 0xFFFC)
}

pub fn encode_mtctr(rs: u32) -> u32 {
    // mtspr 9, rs (SPR=9 => split 5-bit fields: lo=9, hi=0)
    (31 << 26) | ((rs & 31) << 21) | (9 << 16) | (467 << 1)
}

pub fn encode_bctrl() -> u32 {
    // bcctrl 20, 0
    (19 << 26) | (20 << 21) | (528 << 1) | 1
}

pub fn encode_li32(rt: u32, val: u32) -> [u32; 2] {
    let hi = (val >> 16) as u16 as i16;
    let lo = (val & 0xFFFF) as u16;
    [encode_addis(rt, 0, hi), encode_ori(rt, rt, lo)]
}

pub fn build_ppc64_elf(load_vaddr: u32, code: &[u32], rodata: &[u8]) -> Vec<u8> {
    let seg_file_offset = (ELF64_EHDR_SIZE + ELF64_PHDR_SIZE) as u64;
    let entry_opd_vaddr = u64::from(load_vaddr);
    let entry_code_vaddr = u64::from(load_vaddr) + u64::from(OPD_SIZE);
    let seg_size = (OPD_SIZE as usize) + code.len() * 4 + rodata.len();

    let mut out = Vec::with_capacity(seg_file_offset as usize + seg_size);

    // ELF64 Big-Endian header (64 bytes)
    let mut ehdr = [0u8; ELF64_EHDR_SIZE];
    ehdr[0..4].copy_from_slice(b"\x7FELF");
    ehdr[4] = 2; // ELFCLASS64
    ehdr[5] = 2; // ELFDATA2MSB (Big-Endian)
    ehdr[6] = 1; // EV_CURRENT
    ehdr[16..18].copy_from_slice(&2u16.to_be_bytes()); // ET_EXEC
    ehdr[18..20].copy_from_slice(&21u16.to_be_bytes()); // EM_PPC64
    ehdr[20..24].copy_from_slice(&1u32.to_be_bytes()); // EV_CURRENT
    ehdr[24..32].copy_from_slice(&entry_opd_vaddr.to_be_bytes()); // e_entry -> OPD
    ehdr[32..40].copy_from_slice(&(ELF64_EHDR_SIZE as u64).to_be_bytes()); // e_phoff
    ehdr[52..54].copy_from_slice(&(ELF64_EHDR_SIZE as u16).to_be_bytes()); // e_ehsize
    ehdr[54..56].copy_from_slice(&(ELF64_PHDR_SIZE as u16).to_be_bytes()); // e_phentsize
    ehdr[56..58].copy_from_slice(&1u16.to_be_bytes()); // e_phnum
    out.extend_from_slice(&ehdr);

    // Single PT_LOAD program header (56 bytes)
    let mut phdr = [0u8; ELF64_PHDR_SIZE];
    phdr[0..4].copy_from_slice(&1u32.to_be_bytes()); // PT_LOAD
    phdr[4..8].copy_from_slice(&5u32.to_be_bytes()); // PF_R | PF_X
    phdr[8..16].copy_from_slice(&seg_file_offset.to_be_bytes()); // p_offset
    phdr[16..24].copy_from_slice(&u64::from(load_vaddr).to_be_bytes()); // p_vaddr
    phdr[24..32].copy_from_slice(&u64::from(load_vaddr).to_be_bytes()); // p_paddr
    phdr[32..40].copy_from_slice(&(seg_size as u64).to_be_bytes()); // p_filesz
    phdr[40..48].copy_from_slice(&(seg_size as u64).to_be_bytes()); // p_memsz
    phdr[48..56].copy_from_slice(&0x10000u64.to_be_bytes()); // p_align
    out.extend_from_slice(&phdr);

    // OPD descriptor at load_vaddr: { entry_pc: u64, toc: u64 }
    out.extend_from_slice(&entry_code_vaddr.to_be_bytes());
    out.extend_from_slice(&u64::from(load_vaddr).to_be_bytes());

    // Machine code (BE u32 instructions)
    for insn in code {
        out.extend_from_slice(&insn.to_be_bytes());
    }

    // Read-only data
    out.extend_from_slice(rodata);
    out
}

pub fn build_hello_world_elf() -> Vec<u8> {
    let load_vaddr: u32 = 0x0001_0000;
    let msg = b"Hello from PS3 PPU!\n";
    let num_insns: u32 = 10;
    let msg_addr = load_vaddr + OPD_SIZE + num_insns * 4;
    let msg_hi = (msg_addr >> 16) as u16 as i16;
    let msg_lo = (msg_addr & 0xFFFF) as u16;

    let code = [
        encode_addi(11, 0, 403),              // li r11, 403 (sys_tty_write)
        encode_addi(3, 0, 1),                 // li r3, 1 (stdout)
        encode_addis(4, 0, msg_hi),           // lis r4, msg_hi
        encode_ori(4, 4, msg_lo),             // ori r4, r4, msg_lo
        encode_addi(5, 0, msg.len() as i16),  // li r5, msg.len()
        encode_addi(6, 0, 0),                 // li r6, 0 (pwritelen = NULL)
        0x4400_0002,                          // sc
        encode_addi(11, 0, 3),                // li r11, 3 (sys_process_exit)
        encode_addi(3, 0, 0),                 // li r3, 0 (exit status)
        0x4400_0002,                          // sc
    ];
    debug_assert_eq!(code.len() as u32, num_insns);

    build_ppc64_elf(load_vaddr, &code, msg)
}
