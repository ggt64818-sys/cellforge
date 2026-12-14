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

pub fn encode_oris(rs: u32, ra: u32, ui: u16) -> u32 {
    (25 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | u32::from(ui)
}

pub fn encode_li32(rt: u32, val: u32) -> [u32; 2] {
    let hi = (val >> 16) as u16 as i16;
    let lo = (val & 0xFFFF) as u16;
    [encode_addis(rt, 0, hi), encode_ori(rt, rt, lo)]
}

/// Loads any unsigned 32-bit value (including >= 0x8000_0000) into a 64-bit GPR without sign extension.
pub fn encode_li_u32(rt: u32, val: u32) -> [u32; 3] {
    let hi = (val >> 16) as u16;
    let lo = (val & 0xFFFF) as u16;
    [
        encode_addi(rt, 0, 0),
        encode_oris(rt, rt, hi),
        encode_ori(rt, rt, lo),
    ]
}

fn encode_lhz(rt: u32, ra: u32, d: i16) -> u32 {
    (40 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | (d as u16 as u32)
}

fn encode_andi_dot(rs: u32, ra: u32, ui: u16) -> u32 {
    (28 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | u32::from(ui)
}

fn encode_add(rt: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (266 << 1)
}

fn encode_mullw(rt: u32, ra: u32, rb: u32) -> u32 {
    (31 << 26) | ((rt & 31) << 21) | ((ra & 31) << 16) | ((rb & 31) << 11) | (235 << 1)
}

fn encode_slwi(ra: u32, rs: u32, sh: u32) -> u32 {
    // rlwinm ra, rs, sh, 0, 31-sh
    (21 << 26) | ((rs & 31) << 21) | ((ra & 31) << 16) | ((sh & 31) << 11) | (0 << 6) | (((31 - sh) & 31) << 1)
}

fn encode_cmpwi(ra: u32, si: i16) -> u32 {
    (11 << 26) | ((ra & 31) << 16) | (si as u16 as u32)
}

fn encode_bc(bo: u32, bi: u32, rel_bytes: i16) -> u32 {
    (16 << 26) | ((bo & 31) << 21) | ((bi & 31) << 16) | ((rel_bytes as u16 as u32) & 0xFFFC)
}

fn encode_b(rel_bytes: i32) -> u32 {
    (18 << 26) | ((rel_bytes as u32) & 0x03FF_FFFC)
}

fn encode_bl(rel_bytes: i32) -> u32 {
    (18 << 26) | ((rel_bytes as u32) & 0x03FF_FFFC) | 1
}

/// Builds an interactive 2D PS3 PowerPC64 ELF (320x180 ARGB8) that:
/// 1. Calls `cellGcmInit`, `cellGcmSetDisplayBuffer`, and `cellPadInit` via HLE NID stubs.
/// 2. Draws a dark-navy background once, then loops:
///    - Reads `cellPadGetData(0, &stack[0])`
///    - Moves a 32x32 sprite with D-Pad (Right/Left/Down/Up) and changes color with Cross
///    - Erases old sprite rect, draws new sprite rect in RSX VRAM (`0xC010_0000`)
///    - Calls `cellGcmSetFlip(0)`
pub fn build_demo_2d_elf() -> Vec<u8> {
    const HLE_GCM_INIT: u32 = 0x0F00_0090;
    const HLE_GCM_SET_DISP: u32 = 0x0F00_00B0;
    const HLE_GCM_FLIP: u32 = 0x0F00_00C0;
    const HLE_PAD_INIT: u32 = 0x0F00_0100;
    const HLE_PAD_GET_DATA: u32 = 0x0F00_0120;

    const FB_OFFSET: u32 = 0x0010_0000;
    const FB_ADDR: u32 = 0xC010_0000;
    const W: i16 = 320;
    const H: i16 = 180;
    const PITCH: i16 = W * 4;
    const BG_COLOR: u32 = 0xFF10_1828;
    const SPRITE_COLOR: u32 = 0xFF00_E5FF;

    let mut c: Vec<u32> = Vec::new();

    // Helper macro-like push for indirect HLE call
    let call_hle = |code: &mut Vec<u32>, addr: u32| {
        code.extend_from_slice(&encode_li_u32(12, addr));
        code.push(encode_mtctr(12));
        code.push(encode_bctrl());
    };

    // 1. cellGcmInit()
    call_hle(&mut c, HLE_GCM_INIT);

    // 2. cellGcmSetDisplayBuffer(0, FB_OFFSET, PITCH, W, H)
    c.push(encode_addi(3, 0, 0));
    c.extend_from_slice(&encode_li_u32(4, FB_OFFSET));
    c.push(encode_addi(5, 0, PITCH));
    c.push(encode_addi(6, 0, W));
    c.push(encode_addi(7, 0, H));
    call_hle(&mut c, HLE_GCM_SET_DISP);

    // 3. cellPadInit(4)
    c.push(encode_addi(3, 0, 4));
    call_hle(&mut c, HLE_PAD_INIT);

    // 4. Fill background once (320*180 = 57600 pixels -> 4 bytes each)
    c.extend_from_slice(&encode_li_u32(25, FB_ADDR)); // r25 = fb_base
    c.extend_from_slice(&encode_li_u32(26, BG_COLOR)); // r26 = bg_color
    c.extend_from_slice(&encode_li_u32(27, (W as u32) * (H as u32))); // pixel count
    c.push(encode_addi(28, 25, 0)); // cursor
    let bg_loop = c.len();
    c.push(encode_stw(26, 28, 0));
    c.push(encode_addi(28, 28, 4));
    c.push(encode_addi(27, 27, -1));
    c.push(encode_cmpwi(27, 0));
    let bg_back = -(((c.len() - bg_loop) as i16) * 4);
    c.push(encode_bc(4, 2, bg_back)); // bne bg_loop

    // Initialize sprite state: r20 = x (144), r21 = y (74), r22 = color, r23 = old_x, r24 = old_y
    c.push(encode_addi(20, 0, 144));
    c.push(encode_addi(21, 0, 74));
    c.extend_from_slice(&encode_li_u32(22, SPRITE_COLOR));
    c.push(encode_addi(23, 20, 0));
    c.push(encode_addi(24, 21, 0));

    // === MAIN FRAME LOOP ===
    let frame_loop = c.len();

    // Erase old sprite: draw_rect(r3=old_x, r4=old_y, r5=bg_color)
    c.push(encode_addi(3, 23, 0));
    c.push(encode_addi(4, 24, 0));
    c.push(encode_addi(5, 26, 0));
    let patch_bl_erase = c.len();
    c.push(0); // bl draw_rect

    // Poll pad: cellPadGetData(0, r1)
    c.push(encode_addi(3, 0, 0));
    c.push(encode_addi(4, 1, 0));
    call_hle(&mut c, HLE_PAD_GET_DATA);

    // r14 = digital1 (button[2] at offset 8), r15 = digital2 (button[3] at offset 10)
    c.push(encode_lhz(14, 1, 8));
    c.push(encode_lhz(15, 1, 10));

    // Save old_x, old_y
    c.push(encode_addi(23, 20, 0));
    c.push(encode_addi(24, 21, 0));

    // RIGHT (0x20): if pressed && x < 284 => x += 4
    c.push(encode_andi_dot(14, 16, 0x0020));
    c.push(encode_bc(12, 2, 16)); // beq +16 (skip 3 insns)
    c.push(encode_cmpwi(20, 284));
    c.push(encode_bc(4, 0, 8)); // bge +8 (skip addi)
    c.push(encode_addi(20, 20, 4));

    // LEFT (0x80): if pressed && x >= 4 => x -= 4
    c.push(encode_andi_dot(14, 16, 0x0080));
    c.push(encode_bc(12, 2, 16));
    c.push(encode_cmpwi(20, 4));
    c.push(encode_bc(12, 0, 8)); // blt +8
    c.push(encode_addi(20, 20, -4));

    // DOWN (0x40): if pressed && y < 144 => y += 4
    c.push(encode_andi_dot(14, 16, 0x0040));
    c.push(encode_bc(12, 2, 16));
    c.push(encode_cmpwi(21, 144));
    c.push(encode_bc(4, 0, 8));
    c.push(encode_addi(21, 21, 4));

    // UP (0x10): if pressed && y >= 4 => y -= 4
    c.push(encode_andi_dot(14, 16, 0x0010));
    c.push(encode_bc(12, 2, 16));
    c.push(encode_cmpwi(21, 4));
    c.push(encode_bc(12, 0, 8));
    c.push(encode_addi(21, 21, -4));

    // CROSS (0x40 in digital2): cycle sprite color
    c.push(encode_andi_dot(15, 16, 0x0040));
    c.push(encode_bc(12, 2, 16));
    c.push(encode_addis(22, 22, 0x0013));
    c.push(encode_ori(22, 22, 0x2957));
    c.push(encode_oris(22, 22, 0xFF00));

    // Draw new sprite: draw_rect(r3=x, r4=y, r5=color)
    c.push(encode_addi(3, 20, 0));
    c.push(encode_addi(4, 21, 0));
    c.push(encode_addi(5, 22, 0));
    let patch_bl_draw = c.len();
    c.push(0); // bl draw_rect

    // cellGcmSetFlip(0)
    c.push(encode_addi(3, 0, 0));
    call_hle(&mut c, HLE_GCM_FLIP);

    // Loop forever
    let back_to_frame = -(((c.len() - frame_loop) as i32) * 4);
    c.push(encode_b(back_to_frame));

    // === SUBROUTINE: draw_rect(r3=x, r4=y, r5=color) — draws 32x32 box into r25 (FB_ADDR) ===
    let draw_rect_idx = c.len();
    c[patch_bl_erase] = encode_bl(((draw_rect_idx - patch_bl_erase) as i32) * 4);
    c[patch_bl_draw] = encode_bl(((draw_rect_idx - patch_bl_draw) as i32) * 4);

    // r6 = y * PITCH + x * 4 + FB_ADDR
    c.push(encode_addi(7, 0, PITCH));
    c.push(encode_mullw(6, 4, 7)); // r6 = y * PITCH
    c.push(encode_slwi(8, 3, 2)); // r8 = x * 4
    c.push(encode_add(6, 6, 8));
    c.push(encode_add(6, 6, 25)); // row_ptr = FB_ADDR + y*PITCH + x*4

    c.push(encode_addi(9, 0, 32)); // row_count = 32
    let row_loop = c.len();
    c.push(encode_addi(10, 6, 0)); // col_ptr = row_ptr
    c.push(encode_addi(11, 0, 32)); // col_count = 32
    let col_loop = c.len();
    c.push(encode_stw(5, 10, 0));
    c.push(encode_addi(10, 10, 4));
    c.push(encode_addi(11, 11, -1));
    c.push(encode_cmpwi(11, 0));
    let col_back = -(((c.len() - col_loop) as i16) * 4);
    c.push(encode_bc(4, 2, col_back)); // bne col_loop

    c.push(encode_addi(6, 6, PITCH));
    c.push(encode_addi(9, 9, -1));
    c.push(encode_cmpwi(9, 0));
    let row_back = -(((c.len() - row_loop) as i16) * 4);
    c.push(encode_bc(4, 2, row_back)); // bne row_loop

    c.push(0x4E80_0020); // blr

    build_ppc64_elf(0x0001_0000, &c, &[])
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
