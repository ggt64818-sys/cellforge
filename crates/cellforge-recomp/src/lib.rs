//! CellForge Static Recompiler (PS3 PPU ELF64 -> native C -> x86-64 DLL).

pub mod analyzer;
pub mod codegen;
pub mod compiler;
pub mod loader;
pub mod runtime_h;

pub use loader::RecompModule;

#[cfg(test)]
mod tests {
    use super::analyzer::{AnalyzedElf, FuncInfo};
    use super::codegen::generate_c_project;

    #[test]
    fn test_codegen_smoke() {
        // Tiny PPU function: li r3, 42; addi r3, r3, 8; blr
        let elf = AnalyzedElf {
            text_start: 0x0001_0000,
            text_end: 0x0001_000C,
            code: vec![
                0x3860_002A, // addi r3, r0, 42
                0x3863_0008, // addi r3, r3, 8
                0x4E80_0020, // blr
            ],
            funcs: vec![FuncInfo {
                start: 0x0001_0000,
                end: 0x0001_000C,
            }],
        };
        let tmp = std::env::temp_dir().join("cellforge_recomp_smoke_test");
        let gen = generate_c_project(&elf, &tmp, 100).expect("codegen failed");
        assert_eq!(gen.func_count, 1);
        assert_eq!(gen.translated_insns, 3);
        assert_eq!(gen.fallback_insns, 0);
        let unit = std::fs::read_to_string(tmp.join("unit_000.c")).unwrap();
        assert!(unit.contains("fn_00010000"));
        assert!(unit.contains("s->gpr[3] = (uint64_t)(int64_t)(42);"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
