//! PowerPC-64 (PS3 PPU) -> native C code generator.

use std::collections::{BTreeSet, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::analyzer::{AnalyzedElf, FuncInfo};
use crate::runtime_h::RECOMP_RUNTIME_H;

#[inline]
fn bits(insn: u32, start: u32, end: u32) -> u32 {
    let shift = 31 - end;
    let width = end - start + 1;
    let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
    (insn >> shift) & mask
}

#[inline]
fn sext16(v: u32) -> i32 {
    (v as i16) as i32
}

#[inline]
fn sext26(v: u32) -> i32 {
    let mut x = (v & 0x03FF_FFFC) as i32;
    if (x & 0x0200_0000) != 0 {
        x -= 0x0400_0000;
    }
    x
}

#[derive(Debug)]
pub struct GeneratedProject {
    pub c_files: Vec<PathBuf>,
    pub func_count: usize,
    pub translated_insns: usize,
    pub fallback_insns: usize,
}

pub fn generate_c_project(
    elf: &AnalyzedElf,
    out_dir: &Path,
    funcs_per_unit: usize,
) -> Result<GeneratedProject, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir: {e}"))?;
    std::fs::write(out_dir.join("recomp_runtime.h"), RECOMP_RUNTIME_H)
        .map_err(|e| format!("write recomp_runtime.h: {e}"))?;

    let known_funcs: HashSet<u32> = elf.funcs.iter().map(|f| f.start).collect();

    // Emit shared declarations header (`recomp_decls.h`) so units can directly call `fn_XXXXXXXX`.
    let mut decls = String::with_capacity(elf.funcs.len() * 64);
    decls.push_str("#pragma once\n#include \"recomp_runtime.h\"\n\n");
    for f in &elf.funcs {
        let _ = writeln!(
            decls,
            "void fn_{:08X}(PpuThreadState* __restrict s, uint8_t* __restrict base, int64_t* __restrict rem, uint32_t entry_pc);",
            f.start
        );
    }
    std::fs::write(out_dir.join("recomp_decls.h"), decls)
        .map_err(|e| format!("write recomp_decls.h: {e}"))?;

    let mut c_files = Vec::new();
    let mut all_entries: Vec<(u32, u32)> = Vec::with_capacity(elf.funcs.len() * 2);
    let mut translated_insns = 0usize;
    let mut fallback_insns = 0usize;

    let chunk_size = funcs_per_unit.max(1);
    for (unit_idx, chunk) in elf.funcs.chunks(chunk_size).enumerate() {
        let mut src = String::with_capacity(chunk.len() * 1024);
        src.push_str("#include \"recomp_decls.h\"\n\n");
        for f in chunk {
            let (entries, tr, fb) = emit_function(elf, f, &known_funcs, &mut src);
            for ep in entries {
                all_entries.push((ep, f.start));
            }
            translated_insns += tr;
            fallback_insns += fb;
        }
        let unit_path = out_dir.join(format!("unit_{unit_idx:03}.c"));
        std::fs::write(&unit_path, src)
            .map_err(|e| format!("write {}: {e}", unit_path.display()))?;
        c_files.push(unit_path);
    }

    // Emit dispatch & DLL export unit (`recomp_dispatch.c`)
    let mut disp = String::with_capacity(all_entries.len() * 48 + 4096);
    disp.push_str("#include \"recomp_decls.h\"\n#include <stdlib.h>\n\n");
    let _ = writeln!(disp, "const uint32_t cf_text_start = 0x{:08X}u;", elf.text_start);
    let _ = writeln!(disp, "const uint32_t cf_text_end = 0x{:08X}u;", elf.text_end);
    let table_len = ((elf.text_end - elf.text_start) / 4) as usize;
    let _ = writeln!(disp, "static CfFunc cf_fn_storage[{table_len}];");
    disp.push_str("const CfFunc cf_fn_table[1] = { 0 };\n");
    // Override cf_dispatch to use cf_fn_storage via a pointer? Better: define cf_fn_table directly as non-const array!
    // Wait: recomp_runtime.h declared `extern const CfFunc cf_fn_table[];` — we can cast away const once during init!
    disp.clear();
    disp.push_str("#include \"recomp_decls.h\"\n\n");
    let _ = writeln!(disp, "const uint32_t cf_text_start = 0x{:08X}u;", elf.text_start);
    let _ = writeln!(disp, "const uint32_t cf_text_end = 0x{:08X}u;", elf.text_end);
    let _ = writeln!(disp, "CfFunc cf_fn_table_mut[{table_len}];");
    // Alias cf_fn_table to cf_fn_table_mut? No, just declare `extern CfFunc cf_fn_table[];` in runtime_h!
    // Even simpler: use `const CfFunc cf_fn_table[table_len];`? No, C forbids mutating const object (UB/readonly .rdata).
    // Let's write `recomp_runtime.h` with `extern CfFunc cf_fn_table[];` — we'll update runtime_h.rs right after.
    disp.clear();
    disp.push_str("#include \"recomp_decls.h\"\n\n");
    let _ = writeln!(disp, "const uint32_t cf_text_start = 0x{:08X}u;", elf.text_start);
    let _ = writeln!(disp, "const uint32_t cf_text_end = 0x{:08X}u;", elf.text_end);
    let _ = writeln!(disp, "CfFunc cf_fn_table[{table_len}];\n");
    disp.push_str("typedef struct { uint32_t pc; CfFunc fn; } CfEntry;\n");
    disp.push_str("static const CfEntry cf_entries[] = {\n");
    for (ep, fn_start) in &all_entries {
        let _ = writeln!(disp, "    {{ 0x{ep:08X}u, fn_{fn_start:08X} }},");
    }
    disp.push_str("};\n\n");
    disp.push_str("static int cf_inited = 0;\n");
    disp.push_str("static void cf_ensure_init(void) {\n");
    disp.push_str("    if (cf_inited) return;\n");
    disp.push_str("    size_t n = sizeof(cf_entries) / sizeof(cf_entries[0]);\n");
    disp.push_str("    for (size_t i = 0; i < n; i++) {\n");
    disp.push_str("        uint32_t pc = cf_entries[i].pc;\n");
    disp.push_str("        if (pc >= cf_text_start && pc < cf_text_end) {\n");
    disp.push_str("            cf_fn_table[(pc - cf_text_start) >> 2] = cf_entries[i].fn;\n");
    disp.push_str("        }\n");
    disp.push_str("    }\n");
    disp.push_str("    cf_inited = 1;\n");
    disp.push_str("}\n\n");
    disp.push_str("CF_EXPORT void cellforge_recomp_info(uint32_t* text_start, uint32_t* text_end, uint32_t* func_count) {\n");
    disp.push_str("    if (text_start) *text_start = cf_text_start;\n");
    disp.push_str("    if (text_end) *text_end = cf_text_end;\n");
    let _ = writeln!(disp, "    if (func_count) *func_count = {}u;", elf.funcs.len());
    disp.push_str("}\n\n");
    disp.push_str("CF_EXPORT uint64_t cellforge_recomp_run(PpuThreadState* __restrict s, uint8_t* __restrict base, int64_t budget) {\n");
    disp.push_str("    cf_ensure_init();\n");
    disp.push_str("    int64_t rem = budget;\n");
    disp.push_str("    while (rem > 0) {\n");
    disp.push_str("        uint32_t pc = (uint32_t)s->pc;\n");
    disp.push_str("        if (pc < cf_text_start || pc >= cf_text_end || (pc & 3u) != 0u) break;\n");
    disp.push_str("        CfFunc f = cf_fn_table[(pc - cf_text_start) >> 2];\n");
    disp.push_str("        if (!f) break;\n");
    disp.push_str("        int64_t before = rem;\n");
    disp.push_str("        f(s, base, &rem, pc);\n");
    disp.push_str("        int64_t delta = before - rem;\n");
    disp.push_str("        if (delta > 0) s->timebase += (uint64_t)delta * 16ULL;\n");
    disp.push_str("        if (delta == 0 && (uint32_t)s->pc == pc) break;\n");
    disp.push_str("    }\n");
    disp.push_str("    int64_t ran = budget - rem;\n");
    disp.push_str("    return ran > 0 ? (uint64_t)ran : 0ULL;\n");
    disp.push_str("}\n");

    let disp_path = out_dir.join("recomp_dispatch.c");
    std::fs::write(&disp_path, disp)
        .map_err(|e| format!("write recomp_dispatch.c: {e}"))?;
    c_files.push(disp_path);

    Ok(GeneratedProject {
        c_files,
        func_count: elf.funcs.len(),
        translated_insns,
        fallback_insns,
    })
}

fn is_supported(insn: u32) -> bool {
    let op = bits(insn, 0, 5);
    match op {
        7 | 8 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 18 | 20 | 21 | 23 | 24 | 25 | 26 | 27 | 28
        | 29 | 30 | 32 | 33 | 34 | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 48
        | 49 | 50 | 51 | 52 | 53 | 54 | 55 => true,
        19 => {
            let xo = bits(insn, 21, 30);
            matches!(xo, 16 | 33 | 129 | 150 | 193 | 225 | 257 | 289 | 417 | 449 | 528)
        }
        31 => {
            let xo = bits(insn, 21, 30);
            if xo == 371 {
                return false; // mftb -> exit to sync exact timebase
            }
            if xo == 339 {
                let spr = ((bits(insn, 16, 20) << 5) | bits(insn, 11, 15)) & 0x3FF;
                if spr == 268 || spr == 269 {
                    return false; // mfspr TB/TBU -> exit to sync exact timebase
                }
            }
            matches!(
                xo,
                0 | 8
                    | 9
                    | 10
                    | 11
                    | 19
                    | 21
                    | 23
                    | 24
                    | 26
                    | 27
                    | 28
                    | 32
                    | 40
                    | 53
                    | 54
                    | 55
                    | 58
                    | 60
                    | 73
                    | 75
                    | 86
                    | 87
                    | 104
                    | 119
                    | 124
                    | 136
                    | 138
                    | 144
                    | 149
                    | 151
                    | 181
                    | 183
                    | 200
                    | 202
                    | 215
                    | 232
                    | 233
                    | 234
                    | 235
                    | 246
                    | 247
                    | 266
                    | 278
                    | 279
                    | 284
                    | 311
                    | 316
                    | 339
                    | 341
                    | 343
                    | 371
                    | 375
                    | 407
                    | 412
                    | 413
                    | 439
                    | 444
                    | 457
                    | 459
                    | 467
                    | 476
                    | 489
                    | 491
                    | 534
                    | 535
                    | 536
                    | 539
                    | 567
                    | 598
                    | 599
                    | 631
                    | 662
                    | 663
                    | 695
                    | 727
                    | 759
                    | 790
                    | 792
                    | 794
                    | 824
                    | 826
                    | 827
                    | 854
                    | 918
                    | 922
                    | 954
                    | 986
                    | 1014
            ) || {
                // sradi has xo in bits 21..29 = 413
                bits(insn, 21, 29) == 413
            }
        }
        58 => matches!(insn & 3, 0 | 1 | 2), // ld, ldu, lwa
        59 => matches!(bits(insn, 26, 30), 18 | 20 | 21 | 22 | 24 | 25 | 28 | 29 | 30 | 31),
        62 => matches!(insn & 3, 0 | 1),     // std, stdu
        63 => {
            let xo10 = bits(insn, 21, 30);
            let xo5 = bits(insn, 26, 30);
            matches!(xo10, 0 | 12 | 14 | 15 | 32 | 40 | 72 | 136 | 264 | 814 | 815 | 846)
                || matches!(xo5, 18 | 20 | 21 | 22 | 23 | 25 | 26 | 28 | 29 | 30 | 31)
        }
        _ => false,
    }
}

fn emit_function(
    elf: &AnalyzedElf,
    f: &FuncInfo,
    known_funcs: &HashSet<u32>,
    out: &mut String,
) -> (Vec<u32>, usize, usize) {
    let mut labels: BTreeSet<u32> = BTreeSet::new();
    let mut entries: BTreeSet<u32> = BTreeSet::new();
    entries.insert(f.start);

    // Pass 1: find internal branch targets and resume points after calls/fallbacks.
    let mut pc = f.start;
    while pc < f.end {
        let insn = elf.code[((pc - elf.text_start) / 4) as usize];
        let op = bits(insn, 0, 5);
        if !is_supported(insn) {
            if pc + 4 < f.end {
                labels.insert(pc + 4);
                entries.insert(pc + 4);
            }
        } else {
            match op {
                18 => {
                    let aa = (insn & 2) != 0;
                    let lk = (insn & 1) != 0;
                    let li = sext26(insn);
                    let target = if aa { li as u32 } else { pc.wrapping_add(li as u32) };
                    if !lk && target >= f.start && target < f.end {
                        labels.insert(target);
                    }
                    if lk && pc + 4 < f.end {
                        labels.insert(pc + 4);
                        entries.insert(pc + 4);
                    }
                }
                16 => {
                    let aa = (insn & 2) != 0;
                    let lk = (insn & 1) != 0;
                    let bd = sext16(insn & 0xFFFC);
                    let target = if aa { bd as u32 } else { pc.wrapping_add(bd as u32) };
                    if target >= f.start && target < f.end {
                        labels.insert(target);
                    }
                    if lk && pc + 4 < f.end {
                        labels.insert(pc + 4);
                        entries.insert(pc + 4);
                    }
                }
                19 => {
                    let xo = bits(insn, 21, 30);
                    if (xo == 16 || xo == 528) && (insn & 1) != 0 && pc + 4 < f.end {
                        labels.insert(pc + 4);
                        entries.insert(pc + 4);
                    }
                }
                _ => {}
            }
        }
        pc += 4;
    }

    // Register every internal label (loop headers, branch targets, switch cases) as a valid
    // dispatch entry point so yielding on `*rem <= 0` at a loop back-edge resumes in native C
    // instead of falling back to the Rust interpreter!
    for &lbl in &labels {
        entries.insert(lbl);
    }

    let _ = writeln!(
        out,
        "void fn_{:08X}(PpuThreadState* __restrict s, uint8_t* __restrict base, int64_t* __restrict rem, uint32_t entry_pc) {{",
        f.start
    );
    if entries.len() > 1 {
        let _ = writeln!(out, "    if (entry_pc != 0x{:08X}u) {{", f.start);
        out.push_str("        switch (entry_pc) {\n");
        for &ep in &entries {
            if ep != f.start {
                let _ = writeln!(out, "        case 0x{ep:08X}u: goto L_{ep:08X};");
            }
        }
        out.push_str("        default: s->pc = entry_pc; return;\n");
        out.push_str("        }\n    }\n");
    }

    // Pass 2: emit C statements with basic-block step accounting.
    let mut translated = 0usize;
    let mut fallback = 0usize;
    let mut pending_steps: u32 = 0;

    let flush_steps = |out: &mut String, ps: &mut u32| {
        if *ps > 0 {
            let _ = writeln!(out, "    *rem -= {};", *ps);
            *ps = 0;
        }
    };

    let mut pc = f.start;
    while pc < f.end {
        if labels.contains(&pc) {
            flush_steps(out, &mut pending_steps);
            let _ = writeln!(out, "L_{pc:08X}:;");
        }
        let insn = elf.code[((pc - elf.text_start) / 4) as usize];
        if !is_supported(insn) {
            fallback += 1;
            flush_steps(out, &mut pending_steps);
            let _ = writeln!(out, "    s->pc = 0x{pc:08X}u; return;");
            pc += 4;
            continue;
        }
        translated += 1;
        pending_steps += 1;
        emit_insn(pc, insn, f, known_funcs, &mut pending_steps, out);
        pc += 4;
    }
    flush_steps(out, &mut pending_steps);
    let _ = writeln!(out, "    s->pc = 0x{:08X}u;\n}}\n", f.end);

    (entries.into_iter().collect(), translated, fallback)
}

fn emit_ea(ra: u32, d: i32) -> String {
    if ra == 0 {
        format!("(uint32_t)({})", d)
    } else if d == 0 {
        format!("(uint32_t)s->gpr[{ra}]")
    } else {
        format!("(uint32_t)(s->gpr[{ra}] + (uint64_t)(int64_t)({d}))")
    }
}

fn emit_eax(ra: u32, rb: u32) -> String {
    if ra == 0 {
        format!("(uint32_t)s->gpr[{rb}]")
    } else {
        format!("(uint32_t)(s->gpr[{ra}] + s->gpr[{rb}])")
    }
}

fn emit_rc(rc: bool, rd: u32, out: &mut String) {
    if rc {
        let _ = writeln!(out, "    cf_cr0(s, (int64_t)s->gpr[{rd}]);");
    }
}

fn emit_insn(
    pc: u32,
    insn: u32,
    f: &FuncInfo,
    known_funcs: &HashSet<u32>,
    pending_steps: &mut u32,
    out: &mut String,
) {
    let op = bits(insn, 0, 5);
    let rd = bits(insn, 6, 10);
    let ra = bits(insn, 11, 15);
    let rb = bits(insn, 16, 20);
    let uimm = bits(insn, 16, 31);
    let simm = sext16(uimm);
    let rc = (insn & 1) != 0;
    let next_pc = pc.wrapping_add(4);

    match op {
        // mulli
        7 => {
            let _ = writeln!(
                out,
                "    s->gpr[{rd}] = (uint64_t)((int64_t)s->gpr[{ra}] * (int64_t)({simm}));"
            );
        }
        // subfic
        8 => {
            let _ = writeln!(
                out,
                "    {{ uint64_t a = ~s->gpr[{ra}]; uint64_t b = (uint64_t)(int64_t)({simm}); uint64_t r = a + b + 1ULL; cf_set_xer_ca(s, (a + b < a) || (r < a + b)); s->gpr[{rd}] = r; }}"
            );
        }
        // cmpli
        10 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10);
            if l != 0 {
                let _ = writeln!(out, "    cf_cmp_u64(s, {bf}, s->gpr[{ra}], {uimm}ULL);");
            } else {
                let _ = writeln!(out, "    cf_cmp_u64(s, {bf}, (uint32_t)s->gpr[{ra}], {uimm}ULL);");
            }
        }
        // cmpi
        11 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10);
            if l != 0 {
                let _ = writeln!(out, "    cf_cmp_s64(s, {bf}, (int64_t)s->gpr[{ra}], (int64_t)({simm}));");
            } else {
                let _ = writeln!(out, "    cf_cmp_s64(s, {bf}, (int64_t)(int32_t)s->gpr[{ra}], (int64_t)({simm}));");
            }
        }
        // addic / addic.
        12 | 13 => {
            let _ = writeln!(
                out,
                "    {{ uint64_t a = s->gpr[{ra}]; uint64_t b = (uint64_t)(int64_t)({simm}); uint64_t r = a + b; cf_set_xer_ca(s, r < a); s->gpr[{rd}] = r; }}"
            );
            if op == 13 {
                emit_rc(true, rd, out);
            }
        }
        // addi
        14 => {
            if ra == 0 {
                let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)({simm});");
            } else {
                let _ = writeln!(out, "    s->gpr[{rd}] = s->gpr[{ra}] + (uint64_t)(int64_t)({simm});");
            }
        }
        // addis
        15 => {
            let imm = (simm as i64) << 16;
            if ra == 0 {
                let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)({imm}LL);");
            } else {
                let _ = writeln!(out, "    s->gpr[{rd}] = s->gpr[{ra}] + (uint64_t)(int64_t)({imm}LL);");
            }
        }
        // bc / bcl / bca / bcla
        16 => {
            let bo = rd;
            let bi = ra;
            let aa = (insn & 2) != 0;
            let lk = rc;
            let bd = sext16(insn & 0xFFFC);
            let target = if aa { bd as u32 } else { pc.wrapping_add(bd as u32) };
            let steps = *pending_steps;
            *pending_steps = 0;
            if steps > 0 {
                let _ = writeln!(out, "    *rem -= {steps};");
            }
            let _ = writeln!(out, "    if (cf_branch_cond(s, {bo}u, {bi}u)) {{");
            if lk {
                let _ = writeln!(out, "        s->lr = 0x{next_pc:08X}ULL;");
                if known_funcs.contains(&target) {
                    let _ = writeln!(out, "        fn_{target:08X}(s, base, rem, 0x{target:08X}u);");
                } else {
                    let _ = writeln!(out, "        cf_dispatch(s, base, rem, 0x{target:08X}u);");
                }
                let _ = writeln!(out, "        if ((uint32_t)s->pc != 0x{next_pc:08X}u || *rem <= 0) return;");
            } else if target >= f.start && target < f.end {
                if target <= pc {
                    let _ = writeln!(out, "        if (*rem <= 0) {{ s->pc = 0x{target:08X}u; return; }}");
                }
                let _ = writeln!(out, "        goto L_{target:08X};");
            } else if known_funcs.contains(&target) {
                let _ = writeln!(out, "        if (*rem <= 0) {{ s->pc = 0x{target:08X}u; return; }}");
                let _ = writeln!(out, "        fn_{target:08X}(s, base, rem, 0x{target:08X}u); return;");
            } else {
                let _ = writeln!(out, "        s->pc = 0x{target:08X}u; return;");
            }
            out.push_str("    }\n");
        }
        // b / bl / ba / bla
        18 => {
            let aa = (insn & 2) != 0;
            let lk = rc;
            let li = sext26(insn);
            let target = if aa { li as u32 } else { pc.wrapping_add(li as u32) };
            let steps = *pending_steps;
            *pending_steps = 0;
            if steps > 0 {
                let _ = writeln!(out, "    *rem -= {steps};");
            }
            if lk {
                let _ = writeln!(out, "    s->lr = 0x{next_pc:08X}ULL;");
                if known_funcs.contains(&target) {
                    let _ = writeln!(out, "    fn_{target:08X}(s, base, rem, 0x{target:08X}u);");
                } else {
                    let _ = writeln!(out, "    cf_dispatch(s, base, rem, 0x{target:08X}u);");
                }
                let _ = writeln!(out, "    if ((uint32_t)s->pc != 0x{next_pc:08X}u || *rem <= 0) return;");
            } else if target >= f.start && target < f.end {
                if target <= pc {
                    let _ = writeln!(out, "    if (*rem <= 0) {{ s->pc = 0x{target:08X}u; return; }}");
                }
                let _ = writeln!(out, "    goto L_{target:08X};");
            } else if known_funcs.contains(&target) {
                let _ = writeln!(out, "    if (*rem <= 0) {{ s->pc = 0x{target:08X}u; return; }}");
                let _ = writeln!(out, "    fn_{target:08X}(s, base, rem, 0x{target:08X}u); return;");
            } else {
                let _ = writeln!(out, "    s->pc = 0x{target:08X}u; return;");
            }
        }
        // CR logical & bclr / bcctr
        19 => {
            let xo = bits(insn, 21, 30);
            match xo {
                16 => {
                    // bclr / blr
                    let steps = *pending_steps;
                    *pending_steps = 0;
                    if steps > 0 {
                        let _ = writeln!(out, "    *rem -= {steps};");
                    }
                    let _ = writeln!(out, "    if (cf_branch_cond(s, {rd}u, {ra}u)) {{");
                    let _ = writeln!(out, "        uint32_t t = (uint32_t)(s->lr & ~3ULL);");
                    if rc {
                        let _ = writeln!(out, "        s->lr = 0x{next_pc:08X}ULL;");
                        out.push_str("        cf_dispatch(s, base, rem, t);\n");
                        let _ = writeln!(out, "        if ((uint32_t)s->pc != 0x{next_pc:08X}u || *rem <= 0) return;");
                    } else {
                        out.push_str("        s->pc = (uint64_t)t; return;\n");
                    }
                    out.push_str("    }\n");
                }
                528 => {
                    // bcctr / bctr / bctrl
                    let steps = *pending_steps;
                    *pending_steps = 0;
                    if steps > 0 {
                        let _ = writeln!(out, "    *rem -= {steps};");
                    }
                    let _ = writeln!(out, "    if (cf_branch_cond(s, ({rd}u | 4u), {ra}u)) {{");
                    let _ = writeln!(out, "        uint32_t t = (uint32_t)(s->ctr & ~3ULL);");
                    if rc {
                        let _ = writeln!(out, "        s->lr = 0x{next_pc:08X}ULL;");
                        out.push_str("        cf_dispatch(s, base, rem, t);\n");
                        let _ = writeln!(out, "        if ((uint32_t)s->pc != 0x{next_pc:08X}u || *rem <= 0) return;");
                    } else {
                        out.push_str("        if (*rem <= 0) { s->pc = (uint64_t)t; return; }\n");
                        out.push_str("        cf_dispatch(s, base, rem, t); return;\n");
                    }
                    out.push_str("    }\n");
                }
                33 | 129 | 193 | 225 | 257 | 289 | 417 | 449 => {
                    let expr = match xo {
                        33 => "!(a | b)",
                        129 => "a & !b",
                        193 => "a ^ b",
                        225 => "!(a & b)",
                        257 => "a & b",
                        289 => "!(a ^ b)",
                        417 => "a | !b",
                        _ => "a | b",
                    };
                    let _ = writeln!(
                        out,
                        "    {{ int a = cf_cr_bit(s, {ra}u); int b = cf_cr_bit(s, {rb}u); cf_set_cr_bit(s, {rd}u, ({expr}) & 1); }}"
                    );
                }
                _ => {}
            }
        }
        // rlwimi
        20 => {
            let mb = bits(insn, 21, 25);
            let me = bits(insn, 26, 30);
            let _ = writeln!(
                out,
                "    {{ uint64_t r = cf_rotl32_dup((uint32_t)s->gpr[{rd}], {rb}u); uint64_t m = cf_mask32({mb}u, {me}u); s->gpr[{ra}] = (r & m) | (s->gpr[{ra}] & ~m); }}"
            );
            emit_rc(rc, ra, out);
        }
        // rlwinm
        21 => {
            let mb = bits(insn, 21, 25);
            let me = bits(insn, 26, 30);
            let _ = writeln!(
                out,
                "    s->gpr[{ra}] = cf_rotl32_dup((uint32_t)s->gpr[{rd}], {rb}u) & cf_mask32({mb}u, {me}u);"
            );
            emit_rc(rc, ra, out);
        }
        // rlwnm
        23 => {
            let mb = bits(insn, 21, 25);
            let me = bits(insn, 26, 30);
            let _ = writeln!(
                out,
                "    s->gpr[{ra}] = cf_rotl32_dup((uint32_t)s->gpr[{rd}], (uint32_t)s->gpr[{rb}] & 31u) & cf_mask32({mb}u, {me}u);"
            );
            emit_rc(rc, ra, out);
        }
        // ori
        24 => {
            if !(rd == 0 && ra == 0 && uimm == 0) {
                let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] | {uimm}ULL;");
            }
        }
        // oris
        25 => {
            let imm = (uimm as u64) << 16;
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] | 0x{imm:X}ULL;");
        }
        // xori
        26 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] ^ {uimm}ULL;");
        }
        // xoris
        27 => {
            let imm = (uimm as u64) << 16;
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] ^ 0x{imm:X}ULL;");
        }
        // andi.
        28 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] & {uimm}ULL;");
            emit_rc(true, ra, out);
        }
        // andis.
        29 => {
            let imm = (uimm as u64) << 16;
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] & 0x{imm:X}ULL;");
            emit_rc(true, ra, out);
        }
        // 64-bit rotate (op=30)
        30 => {
            let sh = bits(insn, 16, 20) | (bits(insn, 30, 30) << 5);
            let mb_me = bits(insn, 21, 25) | (bits(insn, 26, 26) << 5);
            let xo3 = bits(insn, 27, 29);
            let xo4 = bits(insn, 27, 30);
            match xo3 {
                0 => {
                    // rldicl
                    let _ = writeln!(out, "    s->gpr[{ra}] = cf_rotl64(s->gpr[{rd}], {sh}u) & cf_mask64_mb({mb_me}u);");
                }
                1 => {
                    // rldicr
                    let _ = writeln!(out, "    s->gpr[{ra}] = cf_rotl64(s->gpr[{rd}], {sh}u) & cf_mask64_me({mb_me}u);");
                }
                2 => {
                    // rldic
                    let me = 63 - sh;
                    let _ = writeln!(out, "    s->gpr[{ra}] = cf_rotl64(s->gpr[{rd}], {sh}u) & cf_mask64_range({mb_me}u, {me}u);");
                }
                3 => {
                    // rldimi
                    let me = 63 - sh;
                    let _ = writeln!(out, "    {{ uint64_t r = cf_rotl64(s->gpr[{rd}], {sh}u); uint64_t m = cf_mask64_range({mb_me}u, {me}u); s->gpr[{ra}] = (r & m) | (s->gpr[{ra}] & ~m); }}");
                }
                _ => match xo4 {
                    8 => {
                        // rldcl
                        let _ = writeln!(out, "    s->gpr[{ra}] = cf_rotl64(s->gpr[{rd}], (uint32_t)s->gpr[{rb}] & 63u) & cf_mask64_mb({mb_me}u);");
                    }
                    9 => {
                        // rldcr
                        let _ = writeln!(out, "    s->gpr[{ra}] = cf_rotl64(s->gpr[{rd}], (uint32_t)s->gpr[{rb}] & 63u) & cf_mask64_me({mb_me}u);");
                    }
                    _ => {}
                },
            }
            emit_rc(rc, ra, out);
        }
        // Extended opcode 31
        31 => emit_op31(insn, rd, ra, rb, rc, out),
        // Loads / stores (D-form)
        32 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r32(base, {ea});"); }
        33 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r32(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        34 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r8(base, {ea});"); }
        35 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r8(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        36 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    cf_w32(base, {ea}, (uint32_t)s->gpr[{rd}]);"); }
        37 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w32(base, ea, (uint32_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        38 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    cf_w8(base, {ea}, (uint8_t)s->gpr[{rd}]);"); }
        39 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w8(base, ea, (uint8_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        40 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r16(base, {ea});"); }
        41 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r16(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        42 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)(int16_t)cf_r16(base, {ea});"); }
        43 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)(int64_t)(int16_t)cf_r16(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        44 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    cf_w16(base, {ea}, (uint16_t)s->gpr[{rd}]);"); }
        45 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w16(base, ea, (uint16_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        48 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->fpr[{rd}] = (double)cf_rf32(base, {ea});"); }
        49 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->fpr[{rd}] = (double)cf_rf32(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        50 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    s->fpr[{rd}] = cf_rf64(base, {ea});"); }
        51 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->fpr[{rd}] = cf_rf64(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        52 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    cf_wf32(base, {ea}, (float)s->fpr[{rd}]);"); }
        53 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_wf32(base, ea, (float)s->fpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        54 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    cf_wf64(base, {ea}, s->fpr[{rd}]);"); }
        55 => { let ea = emit_ea(ra, simm); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_wf64(base, ea, s->fpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // DS-form ld / ldu / lwa
        58 => {
            let ds = sext16(uimm & 0xFFFC);
            let ea = emit_ea(ra, ds);
            match insn & 3 {
                0 => { let _ = writeln!(out, "    s->gpr[{rd}] = cf_r64(base, {ea});"); }
                1 => { let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = cf_r64(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
                2 => { let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)(int32_t)cf_r32(base, {ea});"); }
                _ => {}
            }
        }
        // Single-precision FPU (op=59)
        59 => {
            let frc = bits(insn, 21, 25);
            let xo5 = bits(insn, 26, 30);
            match xo5 {
                18 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] / (float)s->fpr[{rb}]);"); }
                20 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] - (float)s->fpr[{rb}]);"); }
                21 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] + (float)s->fpr[{rb}]);"); }
                22 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)sqrtf((float)s->fpr[{rb}]);"); }
                24 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)(1.0f / (float)s->fpr[{rb}]);"); }
                25 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] * (float)s->fpr[{frc}]);"); }
                28 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] * (float)s->fpr[{frc}] - (float)s->fpr[{rb}]);"); }
                29 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)((float)s->fpr[{ra}] * (float)s->fpr[{frc}] + (float)s->fpr[{rb}]);"); }
                30 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)(-((float)s->fpr[{ra}] * (float)s->fpr[{frc}] - (float)s->fpr[{rb}]));"); }
                31 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)(-((float)s->fpr[{ra}] * (float)s->fpr[{frc}] + (float)s->fpr[{rb}]));"); }
                _ => {}
            }
        }
        // DS-form std / stdu
        62 => {
            let ds = sext16(uimm & 0xFFFC);
            let ea = emit_ea(ra, ds);
            match insn & 3 {
                0 => { let _ = writeln!(out, "    cf_w64(base, {ea}, s->gpr[{rd}]);"); }
                1 => { let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w64(base, ea, s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
                _ => {}
            }
        }
        // Double-precision FPU (op=63)
        63 => {
            let frc = bits(insn, 21, 25);
            let xo10 = bits(insn, 21, 30);
            let xo5 = bits(insn, 26, 30);
            match xo10 {
                0 | 32 => {
                    let bf = bits(insn, 6, 8);
                    let _ = writeln!(out, "    cf_cmp_f64(s, {bf}, s->fpr[{ra}], s->fpr[{rb}]);");
                }
                12 => { let _ = writeln!(out, "    s->fpr[{rd}] = (double)(float)s->fpr[{rb}];"); }
                14 | 15 => { let _ = writeln!(out, "    s->fpr[{rd}] = cf_fctiwz(s->fpr[{rb}]);"); }
                40 => { let _ = writeln!(out, "    s->fpr[{rd}] = -s->fpr[{rb}];"); }
                72 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{rb}];"); }
                136 => { let _ = writeln!(out, "    s->fpr[{rd}] = -fabs(s->fpr[{rb}]);"); }
                264 => { let _ = writeln!(out, "    s->fpr[{rd}] = fabs(s->fpr[{rb}]);"); }
                814 | 815 => { let _ = writeln!(out, "    s->fpr[{rd}] = cf_fctidz(s->fpr[{rb}]);"); }
                846 => { let _ = writeln!(out, "    s->fpr[{rd}] = cf_fcfid(s->fpr[{rb}]);"); }
                _ => match xo5 {
                    18 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] / s->fpr[{rb}];"); }
                    20 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] - s->fpr[{rb}];"); }
                    21 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] + s->fpr[{rb}];"); }
                    22 => { let _ = writeln!(out, "    s->fpr[{rd}] = sqrt(s->fpr[{rb}]);"); }
                    23 => { let _ = writeln!(out, "    s->fpr[{rd}] = (s->fpr[{ra}] >= 0.0) ? s->fpr[{frc}] : s->fpr[{rb}];"); }
                    25 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] * s->fpr[{frc}];"); }
                    26 => { let _ = writeln!(out, "    s->fpr[{rd}] = 1.0 / sqrt(s->fpr[{rb}]);"); }
                    28 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] * s->fpr[{frc}] - s->fpr[{rb}];"); }
                    29 => { let _ = writeln!(out, "    s->fpr[{rd}] = s->fpr[{ra}] * s->fpr[{frc}] + s->fpr[{rb}];"); }
                    30 => { let _ = writeln!(out, "    s->fpr[{rd}] = -(s->fpr[{ra}] * s->fpr[{frc}] - s->fpr[{rb}]);"); }
                    31 => { let _ = writeln!(out, "    s->fpr[{rd}] = -(s->fpr[{ra}] * s->fpr[{frc}] + s->fpr[{rb}]);"); }
                    _ => {}
                },
            }
        }
        _ => {}
    }
}

fn emit_op31(insn: u32, rd: u32, ra: u32, rb: u32, rc: bool, out: &mut String) {
    if bits(insn, 21, 29) == 413 {
        // sradi
        let sh = rb | (bits(insn, 30, 30) << 5);
        let _ = writeln!(
            out,
            "    {{ int64_t a = (int64_t)s->gpr[{rd}]; int64_t r = a >> {sh}u; cf_set_xer_ca(s, a < 0 && ({sh}u > 0) && (((uint64_t)a & ((1ULL << {sh}u) - 1ULL)) != 0ULL)); s->gpr[{ra}] = (uint64_t)r; }}"
        );
        emit_rc(rc, ra, out);
        return;
    }

    let xo = bits(insn, 21, 30);
    match xo {
        // cmp
        0 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10);
            if l != 0 {
                let _ = writeln!(out, "    cf_cmp_s64(s, {bf}, (int64_t)s->gpr[{ra}], (int64_t)s->gpr[{rb}]);");
            } else {
                let _ = writeln!(out, "    cf_cmp_s64(s, {bf}, (int64_t)(int32_t)s->gpr[{ra}], (int64_t)(int32_t)s->gpr[{rb}]);");
            }
        }
        // cmpl
        32 => {
            let bf = bits(insn, 6, 8);
            let l = bits(insn, 10, 10);
            if l != 0 {
                let _ = writeln!(out, "    cf_cmp_u64(s, {bf}, s->gpr[{ra}], s->gpr[{rb}]);");
            } else {
                let _ = writeln!(out, "    cf_cmp_u64(s, {bf}, (uint32_t)s->gpr[{ra}], (uint32_t)s->gpr[{rb}]);");
            }
        }
        // subfc
        8 => {
            let _ = writeln!(out, "    {{ uint64_t a = ~s->gpr[{ra}]; uint64_t b = s->gpr[{rb}]; uint64_t t = a + b; uint64_t r = t + 1ULL; cf_set_xer_ca(s, (t < a) || (r < t)); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        // addc
        10 => {
            let _ = writeln!(out, "    {{ uint64_t a = s->gpr[{ra}]; uint64_t b = s->gpr[{rb}]; uint64_t r = a + b; cf_set_xer_ca(s, r < a); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        // mulhwu
        11 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = ((uint64_t)(uint32_t)s->gpr[{ra}] * (uint64_t)(uint32_t)s->gpr[{rb}]) >> 32;");
            emit_rc(rc, rd, out);
        }
        // mfcr
        19 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)s->cr;");
        }
        // mulhdu
        9 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = cf_mulhdu(s->gpr[{ra}], s->gpr[{rb}]);");
            emit_rc(rc, rd, out);
        }
        // ldx / ldux
        21 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = cf_r64(base, {ea});"); }
        53 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = cf_r64(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // lwzx / lwzux
        23 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r32(base, {ea});"); }
        55 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r32(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // slw
        24 => {
            let _ = writeln!(out, "    {{ uint32_t sh = (uint32_t)s->gpr[{rb}] & 63u; s->gpr[{ra}] = (sh < 32u) ? (uint64_t)((uint32_t)s->gpr[{rd}] << sh) : 0ULL; }}");
            emit_rc(rc, ra, out);
        }
        // cntlzw
        26 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = cf_cntlzw((uint32_t)s->gpr[{rd}]);");
            emit_rc(rc, ra, out);
        }
        // sld
        27 => {
            let _ = writeln!(out, "    {{ uint32_t sh = (uint32_t)s->gpr[{rb}] & 127u; s->gpr[{ra}] = (sh < 64u) ? (s->gpr[{rd}] << sh) : 0ULL; }}");
            emit_rc(rc, ra, out);
        }
        // and
        28 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] & s->gpr[{rb}];");
            emit_rc(rc, ra, out);
        }
        // subf
        40 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = s->gpr[{rb}] - s->gpr[{ra}];");
            emit_rc(rc, rd, out);
        }
        // cntlzd
        58 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = cf_cntlzd(s->gpr[{rd}]);");
            emit_rc(rc, ra, out);
        }
        // andc
        60 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] & ~s->gpr[{rb}];");
            emit_rc(rc, ra, out);
        }
        // mulhd / mulhdu
        73 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = cf_mulhd((int64_t)s->gpr[{ra}], (int64_t)s->gpr[{rb}]);");
            emit_rc(rc, rd, out);
        }
        // mulhw
        75 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)(int32_t)((((int64_t)(int32_t)s->gpr[{ra}] * (int64_t)(int32_t)s->gpr[{rb}]) >> 32));");
            emit_rc(rc, rd, out);
        }
        // lbzx / lbzux
        87 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r8(base, {ea});"); }
        119 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r8(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // neg
        104 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = 0ULL - s->gpr[{ra}];");
            emit_rc(rc, rd, out);
        }
        // nor
        124 => {
            let _ = writeln!(out, "    s->gpr[{ra}] = ~(s->gpr[{rd}] | s->gpr[{rb}]);");
            emit_rc(rc, ra, out);
        }
        // subfe
        136 => {
            let _ = writeln!(out, "    {{ uint64_t a = ~s->gpr[{ra}]; uint64_t b = s->gpr[{rb}]; uint64_t c = cf_xer_ca(s); uint64_t t = a + b; uint64_t r = t + c; cf_set_xer_ca(s, (t < a) || (r < t)); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        // adde
        138 => {
            let _ = writeln!(out, "    {{ uint64_t a = s->gpr[{ra}]; uint64_t b = s->gpr[{rb}]; uint64_t c = cf_xer_ca(s); uint64_t t = a + b; uint64_t r = t + c; cf_set_xer_ca(s, (t < a) || (r < t)); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        // mtcrf
        144 => {
            let fxm = bits(insn, 12, 19);
            let mut mask = 0u32;
            for i in 0..8u32 {
                if (fxm & (1 << (7 - i))) != 0 {
                    mask |= 0xFu32 << ((7 - i) * 4);
                }
            }
            let _ = writeln!(out, "    s->cr = (s->cr & ~0x{mask:08X}u) | ((uint32_t)s->gpr[{rd}] & 0x{mask:08X}u);");
        }
        // stdx / stdux / stwx / stwux / stbx / stbux
        149 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w64(base, {ea}, s->gpr[{rd}]);"); }
        181 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w64(base, ea, s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        151 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w32(base, {ea}, (uint32_t)s->gpr[{rd}]);"); }
        183 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w32(base, ea, (uint32_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        215 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w8(base, {ea}, (uint8_t)s->gpr[{rd}]);"); }
        247 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w8(base, ea, (uint8_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // subfze / addze / subfme / addme
        200 => {
            let _ = writeln!(out, "    {{ uint64_t a = ~s->gpr[{ra}]; uint64_t c = cf_xer_ca(s); uint64_t r = a + c; cf_set_xer_ca(s, r < a); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        202 => {
            let _ = writeln!(out, "    {{ uint64_t a = s->gpr[{ra}]; uint64_t c = cf_xer_ca(s); uint64_t r = a + c; cf_set_xer_ca(s, r < a); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        232 => {
            let _ = writeln!(out, "    {{ uint64_t a = ~s->gpr[{ra}]; uint64_t c = cf_xer_ca(s); uint64_t t = a + ~0ULL; uint64_t r = t + c; cf_set_xer_ca(s, (t < a) || (r < t)); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        234 => {
            let _ = writeln!(out, "    {{ uint64_t a = s->gpr[{ra}]; uint64_t c = cf_xer_ca(s); uint64_t t = a + ~0ULL; uint64_t r = t + c; cf_set_xer_ca(s, (t < a) || (r < t)); s->gpr[{rd}] = r; }}");
            emit_rc(rc, rd, out);
        }
        // mulld / mullw
        233 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)((int64_t)s->gpr[{ra}] * (int64_t)s->gpr[{rb}]);");
            emit_rc(rc, rd, out);
        }
        235 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)((int64_t)(int32_t)s->gpr[{ra}] * (int64_t)(int32_t)s->gpr[{rb}]);");
            emit_rc(rc, rd, out);
        }
        // add
        266 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = s->gpr[{ra}] + s->gpr[{rb}];");
            emit_rc(rc, rd, out);
        }
        // lhzx / lhzux / lhax / lhaux / sthx / sthux
        279 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r16(base, {ea});"); }
        311 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)cf_r16(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        343 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)(int16_t)cf_r16(base, {ea});"); }
        375 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->gpr[{rd}] = (uint64_t)(int64_t)(int16_t)cf_r16(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        407 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w16(base, {ea}, (uint16_t)s->gpr[{rd}]);"); }
        439 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_w16(base, ea, (uint16_t)s->gpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // eqv / xor / orc / or / nand
        284 => { let _ = writeln!(out, "    s->gpr[{ra}] = ~(s->gpr[{rd}] ^ s->gpr[{rb}]);"); emit_rc(rc, ra, out); }
        316 => { let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] ^ s->gpr[{rb}];"); emit_rc(rc, ra, out); }
        412 => { let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] | ~s->gpr[{rb}];"); emit_rc(rc, ra, out); }
        444 => { let _ = writeln!(out, "    s->gpr[{ra}] = s->gpr[{rd}] | s->gpr[{rb}];"); emit_rc(rc, ra, out); }
        476 => { let _ = writeln!(out, "    s->gpr[{ra}] = ~(s->gpr[{rd}] & s->gpr[{rb}]);"); emit_rc(rc, ra, out); }
        // lwax
        341 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)(int64_t)(int32_t)cf_r32(base, {ea});"); }
        // mfspr / mftb / mtspr
        339 | 371 => {
            let spr = ((bits(insn, 16, 20) << 5) | bits(insn, 11, 15)) & 0x3FF;
            match spr {
                1 => { let _ = writeln!(out, "    s->gpr[{rd}] = s->xer;"); }
                8 => { let _ = writeln!(out, "    s->gpr[{rd}] = s->lr;"); }
                9 => { let _ = writeln!(out, "    s->gpr[{rd}] = s->ctr;"); }
                268 => { let _ = writeln!(out, "    s->timebase += 16ULL; s->gpr[{rd}] = s->timebase;"); }
                269 => { let _ = writeln!(out, "    s->timebase += 16ULL; s->gpr[{rd}] = s->timebase >> 32;"); }
                _ => { let _ = writeln!(out, "    s->gpr[{rd}] = 0ULL;"); }
            }
        }
        467 => {
            let spr = ((bits(insn, 16, 20) << 5) | bits(insn, 11, 15)) & 0x3FF;
            match spr {
                1 => { let _ = writeln!(out, "    s->xer = s->gpr[{rd}];"); }
                8 => { let _ = writeln!(out, "    s->lr = s->gpr[{rd}];"); }
                9 => { let _ = writeln!(out, "    s->ctr = s->gpr[{rd}];"); }
                _ => {}
            }
        }
        // divdu / divwu / divd / divw
        457 => {
            let _ = writeln!(out, "    s->gpr[{rd}] = s->gpr[{rb}] ? (s->gpr[{ra}] / s->gpr[{rb}]) : 0ULL;");
            emit_rc(rc, rd, out);
        }
        459 => {
            let _ = writeln!(out, "    {{ uint32_t b = (uint32_t)s->gpr[{rb}]; s->gpr[{rd}] = b ? (uint64_t)((uint32_t)s->gpr[{ra}] / b) : 0ULL; }}");
            emit_rc(rc, rd, out);
        }
        489 => {
            let _ = writeln!(out, "    {{ int64_t a = (int64_t)s->gpr[{ra}]; int64_t b = (int64_t)s->gpr[{rb}]; s->gpr[{rd}] = (b == 0 || (a == INT64_MIN && b == -1)) ? 0ULL : (uint64_t)(a / b); }}");
            emit_rc(rc, rd, out);
        }
        491 => {
            let _ = writeln!(out, "    {{ int32_t a = (int32_t)s->gpr[{ra}]; int32_t b = (int32_t)s->gpr[{rb}]; s->gpr[{rd}] = (b == 0 || (a == INT32_MIN && b == -1)) ? 0ULL : (uint64_t)(uint32_t)(a / b); }}");
            emit_rc(rc, rd, out);
        }
        // lwbrx / stwbrx / lhbrx / sthbrx
        534 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r32le(base, {ea});"); }
        662 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w32le(base, {ea}, (uint32_t)s->gpr[{rd}]);"); }
        790 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->gpr[{rd}] = (uint64_t)cf_r16le(base, {ea});"); }
        918 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_w16le(base, {ea}, (uint16_t)s->gpr[{rd}]);"); }
        // lfsx / lfsux / lfdx / lfdux / stfsx / stfsux / stfdx / stfdux
        535 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->fpr[{rd}] = (double)cf_rf32(base, {ea});"); }
        567 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->fpr[{rd}] = (double)cf_rf32(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        599 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    s->fpr[{rd}] = cf_rf64(base, {ea});"); }
        631 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; s->fpr[{rd}] = cf_rf64(base, ea); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        663 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_wf32(base, {ea}, (float)s->fpr[{rd}]);"); }
        695 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_wf32(base, ea, (float)s->fpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        727 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    cf_wf64(base, {ea}, s->fpr[{rd}]);"); }
        759 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    {{ uint32_t ea = {ea}; cf_wf64(base, ea, s->fpr[{rd}]); s->gpr[{ra}] = (uint64_t)ea; }}"); }
        // srw / srd
        536 => {
            let _ = writeln!(out, "    {{ uint32_t sh = (uint32_t)s->gpr[{rb}] & 63u; s->gpr[{ra}] = (sh < 32u) ? (uint64_t)((uint32_t)s->gpr[{rd}] >> sh) : 0ULL; }}");
            emit_rc(rc, ra, out);
        }
        539 => {
            let _ = writeln!(out, "    {{ uint32_t sh = (uint32_t)s->gpr[{rb}] & 127u; s->gpr[{ra}] = (sh < 64u) ? (s->gpr[{rd}] >> sh) : 0ULL; }}");
            emit_rc(rc, ra, out);
        }
        // sraw / srawi / srad
        792 => {
            let _ = writeln!(out, "    {{ int32_t a = (int32_t)s->gpr[{rd}]; uint32_t sh = (uint32_t)s->gpr[{rb}] & 63u; int32_t r = (sh < 32u) ? (a >> sh) : (a >> 31); cf_set_xer_ca(s, a < 0 && sh > 0 && ((sh >= 32u && a != 0) || (sh < 32u && (((uint32_t)a & ((1u << sh) - 1u)) != 0u)))); s->gpr[{ra}] = (uint64_t)(int64_t)r; }}");
            emit_rc(rc, ra, out);
        }
        824 => {
            let _ = writeln!(out, "    {{ int32_t a = (int32_t)s->gpr[{rd}]; int32_t r = a >> {rb}u; cf_set_xer_ca(s, a < 0 && ({rb}u > 0) && (((uint32_t)a & ((1u << {rb}u) - 1u)) != 0u)); s->gpr[{ra}] = (uint64_t)(int64_t)r; }}");
            emit_rc(rc, ra, out);
        }
        794 => {
            let _ = writeln!(out, "    {{ int64_t a = (int64_t)s->gpr[{rd}]; uint32_t sh = (uint32_t)s->gpr[{rb}] & 127u; int64_t r = (sh < 64u) ? (a >> sh) : (a >> 63); cf_set_xer_ca(s, a < 0 && sh > 0 && ((sh >= 64u && a != 0) || (sh < 64u && (((uint64_t)a & ((1ULL << sh) - 1ULL)) != 0ULL)))); s->gpr[{ra}] = (uint64_t)r; }}");
            emit_rc(rc, ra, out);
        }
        // extsh / extsb / extsw
        922 => { let _ = writeln!(out, "    s->gpr[{ra}] = (uint64_t)(int64_t)(int16_t)s->gpr[{rd}];"); emit_rc(rc, ra, out); }
        954 => { let _ = writeln!(out, "    s->gpr[{ra}] = (uint64_t)(int64_t)(int8_t)s->gpr[{rd}];"); emit_rc(rc, ra, out); }
        986 => { let _ = writeln!(out, "    s->gpr[{ra}] = (uint64_t)(int64_t)(int32_t)s->gpr[{rd}];"); emit_rc(rc, ra, out); }
        // dcbz (zero 128-byte Cell PPU cache line)
        1014 => { let ea = emit_eax(ra, rb); let _ = writeln!(out, "    memset(base + (({ea}) & ~127u), 0, 128);"); }
        // Cache hints & memory barriers (dcbst, dcbf, dcbtst, dcbt, sync/lwsync, eieio) -> no-op
        54 | 86 | 246 | 278 | 598 | 854 => {}
        _ => {}
    }
}
