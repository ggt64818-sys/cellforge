use std::collections::HashMap;

use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE};

pub const HLE_SYSCALL_BASE: u64 = 0x10000;
pub const HLE_STUB_PAGE: u32 = 0x0F00_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HleFunction {
    CellSysutilCheckCallback = 0,
    CellFsOpen = 1,
    CellFsRead = 2,
    CellFsWrite = 3,
    CellFsClose = 4,
    CellFsLseek = 5,
    CellFsStat = 6,
    SysProcessExit = 7,
    SysPpuThreadExit = 8,
    CellGcmInit = 9,
    CellGcmGetConfiguration = 10,
    CellGcmSetDisplayBuffer = 11,
    CellGcmSetFlip = 12,
    CellGcmGetFlipStatus = 13,
    CellGcmResetFlipStatus = 14,
    CellGcmSetWaitFlip = 15,
    CellPadInit = 16,
    CellPadEnd = 17,
    CellPadGetData = 18,
    CellPadGetInfo2 = 19,
    CellAudioInit = 20,
    CellAudioQuit = 21,
    CellAudioPortOpen = 22,
    CellAudioPortStart = 23,
    CellAudioPortStop = 24,
    CellAudioPortClose = 25,
    CellAudioGetPortConfig = 26,
    CellSysutilGetSystemParamInt = 27,
}

impl HleFunction {
    pub fn from_syscall_num(num: u64) -> Option<Self> {
        if num < HLE_SYSCALL_BASE {
            return None;
        }
        match num - HLE_SYSCALL_BASE {
            0 => Some(Self::CellSysutilCheckCallback),
            1 => Some(Self::CellFsOpen),
            2 => Some(Self::CellFsRead),
            3 => Some(Self::CellFsWrite),
            4 => Some(Self::CellFsClose),
            5 => Some(Self::CellFsLseek),
            6 => Some(Self::CellFsStat),
            7 => Some(Self::SysProcessExit),
            8 => Some(Self::SysPpuThreadExit),
            9 => Some(Self::CellGcmInit),
            10 => Some(Self::CellGcmGetConfiguration),
            11 => Some(Self::CellGcmSetDisplayBuffer),
            12 => Some(Self::CellGcmSetFlip),
            13 => Some(Self::CellGcmGetFlipStatus),
            14 => Some(Self::CellGcmResetFlipStatus),
            15 => Some(Self::CellGcmSetWaitFlip),
            16 => Some(Self::CellPadInit),
            17 => Some(Self::CellPadEnd),
            18 => Some(Self::CellPadGetData),
            19 => Some(Self::CellPadGetInfo2),
            20 => Some(Self::CellAudioInit),
            21 => Some(Self::CellAudioQuit),
            22 => Some(Self::CellAudioPortOpen),
            23 => Some(Self::CellAudioPortStart),
            24 => Some(Self::CellAudioPortStop),
            25 => Some(Self::CellAudioPortClose),
            26 => Some(Self::CellAudioGetPortConfig),
            27 => Some(Self::CellSysutilGetSystemParamInt),
            _ => None,
        }
    }
}

pub struct HleRegistry {
    nid_to_stub: HashMap<(String, u32), u32>,
    next_stub_addr: u32,
}

impl Default for HleRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl HleRegistry {
    pub fn new() -> Self {
        Self {
            nid_to_stub: HashMap::new(),
            next_stub_addr: HLE_STUB_PAGE,
        }
    }

    pub fn install_default_stubs(&mut self, mem: &MemoryBus) -> Result<(), MemoryError> {
        if !mem.is_mapped(HLE_STUB_PAGE, PAGE_SIZE) {
            mem.map_region(HLE_STUB_PAGE, PAGE_SIZE)?;
        }
        let defaults: &[(&str, u32, HleFunction)] = &[
            ("cellSysutil", 0x189A_74DA, HleFunction::CellSysutilCheckCallback),
            ("cellFs", 0x718B_F5F8, HleFunction::CellFsOpen),
            ("cellFs", 0x4D5F_F8E2, HleFunction::CellFsRead),
            ("cellFs", 0xECDC_F2AB, HleFunction::CellFsWrite),
            ("cellFs", 0x2CB5_1F0D, HleFunction::CellFsClose),
            ("cellFs", 0xA397_D042, HleFunction::CellFsLseek),
            ("cellFs", 0x7DE6_DCED, HleFunction::CellFsStat),
            ("sysPrxForUser", 0xE6F2_C1E7, HleFunction::SysProcessExit),
            ("sysPrxForUser", 0xAFF0_80A4, HleFunction::SysPpuThreadExit),
            ("cellGcmSys", 0x15BA_E46B, HleFunction::CellGcmInit),
            ("cellGcmSys", 0xE315_A0B2, HleFunction::CellGcmGetConfiguration),
            ("cellGcmSys", 0xA53D_12AE, HleFunction::CellGcmSetDisplayBuffer),
            ("cellGcmSys", 0xDC09_357E, HleFunction::CellGcmSetFlip),
            ("cellGcmSys", 0x72A5_77CE, HleFunction::CellGcmGetFlipStatus),
            ("cellGcmSys", 0xB2E7_61D4, HleFunction::CellGcmResetFlipStatus),
            ("cellGcmSys", 0x983F_B9AA, HleFunction::CellGcmSetWaitFlip),
            ("sys_io", 0x1CF9_8800, HleFunction::CellPadInit),
            ("sys_io", 0x4D9B_75D5, HleFunction::CellPadEnd),
            ("sys_io", 0x8B72_CDA1, HleFunction::CellPadGetData),
            ("sys_io", 0xA703_A51D, HleFunction::CellPadGetInfo2),
            ("cellAudio", 0x0B16_8F92, HleFunction::CellAudioInit),
            ("cellAudio", 0xCA5A_C370, HleFunction::CellAudioQuit),
            ("cellAudio", 0xCD7B_C431, HleFunction::CellAudioPortOpen),
            ("cellAudio", 0x89BE_28F2, HleFunction::CellAudioPortStart),
            ("cellAudio", 0x5B1E_2C73, HleFunction::CellAudioPortStop),
            ("cellAudio", 0x4129_FE2D, HleFunction::CellAudioPortClose),
            ("cellAudio", 0x74A6_6AF0, HleFunction::CellAudioGetPortConfig),
            ("cellSysutil", 0x40E8_95D3, HleFunction::CellSysutilGetSystemParamInt),
        ];
        for &(module, nid, func) in defaults {
            self.install_stub(mem, module, nid, func)?;
        }
        Ok(())
    }

    fn install_stub(
        &mut self,
        mem: &MemoryBus,
        module: &str,
        nid: u32,
        func: HleFunction,
    ) -> Result<u32, MemoryError> {
        let addr = self.next_stub_addr;
        self.next_stub_addr += 16;

        let sc_num = (HLE_SYSCALL_BASE + func as u64) as u32;
        let hi = ((sc_num >> 16) & 0xFFFF) as u32;
        let lo = (sc_num & 0xFFFF) as u32;

        // lis r11, hi  (addis r11, 0, hi)
        let lis_r11 = (15u32 << 26) | (11 << 21) | hi;
        // ori r11, r11, lo
        let ori_r11 = (24u32 << 26) | (11 << 21) | (11 << 16) | lo;
        // sc
        let sc = 0x4400_0002u32;
        // blr
        let blr = 0x4E80_0020u32;

        mem.write_u32(addr, lis_r11)?;
        mem.write_u32(addr + 4, ori_r11)?;
        mem.write_u32(addr + 8, sc)?;
        mem.write_u32(addr + 12, blr)?;

        self.nid_to_stub.insert((module.to_owned(), nid), addr);
        Ok(addr)
    }

    pub fn lookup_stub_addr(&self, module: &str, nid: u32) -> Option<u32> {
        self.nid_to_stub.get(&(module.to_owned(), nid)).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cellforge_memory::MemoryBus;
    use cellforge_ppu::{PpuBackend, PpuInterpreter, PpuThreadState, StepOutcome};

    #[test]
    fn test_hle_registry_installs_callable_nid_stubs() {
        let mem = MemoryBus::new().unwrap();
        let mut reg = HleRegistry::new();
        reg.install_default_stubs(&mem).unwrap();

        let stub_addr = reg.lookup_stub_addr("cellSysutil", 0x189A_74DA).unwrap();
        let mut state = PpuThreadState::new(1);
        state.pc = u64::from(stub_addr);
        state.lr = 0x0001_0040;

        let mut interp = PpuInterpreter;
        assert_eq!(interp.step(&mut state, &mem).unwrap(), StepOutcome::Continue);
        assert_eq!(interp.step(&mut state, &mem).unwrap(), StepOutcome::Continue);
        assert_eq!(interp.step(&mut state, &mem).unwrap(), StepOutcome::Syscall);
        assert_eq!(
            HleFunction::from_syscall_num(state.gpr[11]),
            Some(HleFunction::CellSysutilCheckCallback)
        );
        // Next instruction in stub is `blr`, returning to LR
        assert_eq!(interp.step(&mut state, &mem).unwrap(), StepOutcome::Continue);
        assert_eq!(state.pc, 0x0001_0040);
    }
}
