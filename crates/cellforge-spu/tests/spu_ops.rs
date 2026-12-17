use cellforge_memory::MemoryBus;
use cellforge_spu::{SpuBackend, SpuInterpreter, SpuStepOutcome, SpuThreadState};

// In SPU Architecture v1.2 section 3.4:
//   bits 0..3 = OP4, 4..10 = RT, 11..17 = RB, 18..24 = RA, 25..31 = RC !
fn enc_rrr(op4: u32, rt_4_10: u32, rb_11_17: u32, ra_18_24: u32, rc_25_31: u32) -> u32 {
    (op4 << 28)
        | ((rt_4_10 & 0x7F) << 21)
        | ((rb_11_17 & 0x7F) << 14)
        | ((ra_18_24 & 0x7F) << 7)
        | (rc_25_31 & 0x7F)
}

fn enc_rr(op11: u32, rb: u32, ra: u32, rt: u32) -> u32 {
    (op11 << 21) | ((rb & 0x7F) << 14) | ((ra & 0x7F) << 7) | (rt & 0x7F)
}

fn enc_ri8(op10: u32, i8_u: u32, ra: u32, rt: u32) -> u32 {
    (op10 << 22) | ((i8_u & 0xFF) << 14) | ((ra & 0x7F) << 7) | (rt & 0x7F)
}

fn enc_ri10(op8: u32, i10_s: i32, ra: u32, rt: u32) -> u32 {
    (op8 << 24) | (((i10_s as u32) & 0x3FF) << 14) | ((ra & 0x7F) << 7) | (rt & 0x7F)
}

fn enc_ri16(op9: u32, i16_u: u32, rt: u32) -> u32 {
    (op9 << 23) | ((i16_u & 0xFFFF) << 7) | (rt & 0x7F)
}

fn step_one(state: &mut SpuThreadState, mem: &MemoryBus, insn: u32) -> SpuStepOutcome {
    let pc = state.pc;
    state.ls_write_u32(pc, insn);
    SpuInterpreter.step(state, mem).expect("step should succeed")
}

#[test]
fn test_spu_selb_and_shufb_and_fsmbi() {
    let mem = MemoryBus::new().unwrap();
    let mut s = SpuThreadState::new(0);

    // selb: op4 = 0x8, RT = RC(25..31), RA = 18..24, RB = 11..17, RC = 4..10?
    // Wait: Cell SPU RRR encoding: bits 4..10 = RT (actually RC in decoder? Wait: decoder swaps? Let's test!).
    // In decoder: op4=0x8 => `(RA & !RC) | (RB & RC)`. Wait: let's check both `selb` & `shufb` bitfields!
    s.gpr[1] = [0xAAAA_AAAA, 0x0000_0000, 0x1234_5678, 0xFFFF_0000]; // RA
    s.gpr[2] = [0x5555_5555, 0xFFFF_FFFF, 0xABCD_EF01, 0x0000_FFFF]; // RB
    s.gpr[3] = [0x0F0F_0F0F, 0xF0F0_F0F0, 0xFFFF_0000, 0x00FF_00FF]; // RC
    // Encoded in BE bitfields (4..10=rT_field, 11..17=rB, 18..24=rA, 25..31=rC_field)
    // Wait: in SPU ISA, RRR format has RT at bits 4..10 and RC at bits 25..31, OR RT at 25..31 and RC at 4..10?!
    // In SPU Architecture v1.2 section 3.4:
    //   bits 0..3 = OP4, 4..10 = RT, 11..17 = RB, 18..24 = RA, 25..31 = RC !
    s.pc = 0x100;
    let insn = enc_rrr(0x8, 4, 2, 1, 3);
    assert!(matches!(step_one(&mut s, &mem, insn), SpuStepOutcome::Continue));
    assert_eq!(s.gpr[4], [0xA5A5_A5A5, 0xF0F0_F0F0, 0xABCD_5678, 0xFF00_00FF]);

    // shufb: op4 = 0xB, pattern picks byte 0 (a[0]>>24 = 0xAA), byte 16 (b[0]>>24 = 0x55), 0x80->0x00, 0xC0->0xFF, 0xE0->0x80
    s.gpr[5] = [0x00_10_80_C0, 0xE0_01_11_FF, 0x02_03_12_13, 0x04_05_14_15];
    let insn = enc_rrr(0xB, 6, 2, 1, 5);
    assert!(matches!(step_one(&mut s, &mem, insn), SpuStepOutcome::Continue));
    assert_eq!(s.gpr[6][0], 0xAA_55_00_FF);
    assert_eq!(s.gpr[6][1], 0x80_AA_55_80); // a byte1=0xAA, b byte1=0x55, 0xFF->0x80 (since &0xE0 == 0xE0)

    // fsmbi: op9 = 0x065, imm = 0xF0A5 -> bytes 0..3=FF, 4..7=00, 8=FF,9=00,10=FF,11=00, 12=00,13=FF,14=00,15=FF
    let insn = enc_ri16(0x065, 0xF0A5, 7);
    assert!(matches!(step_one(&mut s, &mem, insn), SpuStepOutcome::Continue));
    assert_eq!(
        s.gpr[7],
        [0xFFFF_FFFF, 0x0000_0000, 0xFF00_FF00, 0x00FF_00FF]
    );
}

#[test]
fn test_spu_c_d_x_and_quad_shifts() {
    let mem = MemoryBus::new().unwrap();
    let mut s = SpuThreadState::new(0);
    s.pc = 0x200;
    s.gpr[1] = [0x1004, 0, 0, 0];

    // cwd rt=2, i7=4(r1) => t = (0x1004 + 4) & 0xF = 8 => bytes 8..11 = 00,01,02,03
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1F6, 4, 1, 2)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[2], [0x1011_1213, 0x1415_1617, 0x0001_0203, 0x1C1D_1E1F]);

    // cbd rt=3, i7=1(r1) => t = (0x1004 + 1) & 0xF = 5 => byte 5 = 0x03
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1F4, 1, 1, 3)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[3][1], 0x1403_1617);

    // cbx rt=4, rb=5(r1) -> r1[0]+r5[0] = 0x100F => byte 15 = 0x03
    s.gpr[5] = [0x0B, 0, 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1D4, 5, 1, 4)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[4][3], 0x1C1D_1E03);

    // shlqbyi rt=6, ra=7, count=2 bytes
    s.gpr[7] = [0x0001_0203, 0x0405_0607, 0x0809_0A0B, 0x0C0D_0E0F];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1FF, 2, 7, 6)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[6], [0x0203_0405, 0x0607_0809, 0x0A0B_0C0D, 0x0E0F_0000]);

    // rotqbyi rt=8, ra=7, count=4 bytes
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1FC, 4, 7, 8)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[8], [0x0405_0607, 0x0809_0A0B, 0x0C0D_0E0F, 0x0001_0203]);

    // rotqmbyi rt=9, ra=7, i7=-4 (0x7C -> shift right 4 bytes)
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1FD, 0x7C, 7, 9)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[9], [0x0000_0000, 0x0001_0203, 0x0405_0607, 0x0809_0A0B]);

    // rotqbi rt=10, ra=7, rb=11(4 bits left)
    s.gpr[11] = [4, 0, 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1D8, 11, 7, 10)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[10][0], 0x0010_2030);
    assert_eq!(s.gpr[10][3], 0xC0D0_E0F0);
}

#[test]
fn test_spu_float_convs_recip_sumb_popcnt_trap() {
    let mem = MemoryBus::new().unwrap();
    let mut s = SpuThreadState::new(0);
    s.pc = 0x300;

    // csflt: op10 = 0x1DA, i8 = 155 (scale 2^0)
    s.gpr[1] = [(-5i32) as u32, 0, 42, 100];
    assert!(matches!(
        step_one(&mut s, &mem, enc_ri8(0x1DA, 155, 1, 2)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(f32::from_bits(s.gpr[2][0]), -5.0);
    assert_eq!(f32::from_bits(s.gpr[2][2]), 42.0);

    // cuflt: op10 = 0x1DB, i8 = 154 (scale = 1 -> 2^-1)
    assert!(matches!(
        step_one(&mut s, &mem, enc_ri8(0x1DB, 154, 1, 3)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(f32::from_bits(s.gpr[3][2]), 21.0);

    // cflts: op10 = 0x1D8, i8 = 173 (scale 0) -> float * 2^(173 - 173) = float
    s.gpr[4] = [(-3.75f32).to_bits(), 12.5f32.to_bits(), 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_ri8(0x1D8, 173, 4, 5)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[5][0] as i32, -3);
    assert_eq!(s.gpr[5][1] as i32, 12);

    // frest & frsqest & fi
    s.gpr[6] = [4.0f32.to_bits(), 0.5f32.to_bits(), 9.0f32.to_bits(), 16.0f32.to_bits()];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1B8, 0, 6, 7)),
        SpuStepOutcome::Continue
    ));
    assert!((f32::from_bits(s.gpr[7][0]) - 0.25).abs() < 1e-6);
    assert!((f32::from_bits(s.gpr[7][1]) - 2.0).abs() < 1e-6);
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x1B9, 0, 6, 8)),
        SpuStepOutcome::Continue
    ));
    assert!((f32::from_bits(s.gpr[8][0]) - 0.5).abs() < 1e-6);
    assert!((f32::from_bits(s.gpr[8][2]) - (1.0 / 3.0)).abs() < 1e-6);

    // sumb: 0x253, rt[i] = (sum_bytes(b[i]) << 16) | sum_bytes(a[i])
    s.gpr[9] = [0x0102_0304, 0, 0, 0];
    s.gpr[10] = [0x1020_3040, 0, 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x253, 10, 9, 11)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[11][0], (0xA0 << 16) | 0x0A);

    // cntb (0x2B4), clz (0x2A5), xswd (0x2A6)
    s.gpr[12] = [0xFF00_0F01, 0x8000_0000, 0, (-2i32) as u32];
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x2B4, 0, 12, 13)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[13][0], 0x0800_0401);
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x2A5, 0, 12, 14)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[14][1], 0);
    assert_eq!(s.gpr[14][2], 32);
    assert!(matches!(
        step_one(&mut s, &mem, enc_rr(0x2A6, 0, 12, 15)),
        SpuStepOutcome::Continue
    ));
    assert_eq!(s.gpr[15], [0xFFFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, (-2i32) as u32]);

    // heqi (0x7F): not equal continues, equal halts with Stop(0x3FFF)
    s.gpr[16] = [5, 0, 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_ri10(0x7F, -1, 16, 0)),
        SpuStepOutcome::Continue
    ));
    s.gpr[16] = [(-1i32) as u32, 0, 0, 0];
    assert!(matches!(
        step_one(&mut s, &mem, enc_ri10(0x7F, -1, 16, 0)),
        SpuStepOutcome::Stop(0x3FFF)
    ));
}
