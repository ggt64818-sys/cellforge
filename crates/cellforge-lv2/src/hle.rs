use std::collections::HashMap;

use cellforge_memory::{MemoryBus, MemoryError, PAGE_SIZE};

pub const HLE_SYSCALL_BASE: u64 = 0x10000;
pub const HLE_UNRESOLVED_BASE: u64 = 0x20000;
pub const HLE_STUB_PAGE: u32 = 0x0F00_0000;
pub const HLE_OPD_PAGE: u32 = 0x0F01_0000;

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
    CellSysmoduleInitialize = 28,
    CellSysmoduleLoadModule = 29,
    CellSysmoduleUnloadModule = 30,
    CellSysmoduleIsLoaded = 31,
    SysPpuThreadGetId = 32,
    SysLwmutexCreate = 33,
    SysLwmutexDestroy = 34,
    SysLwmutexLock = 35,
    SysLwmutexUnlock = 36,
    SysMmapperAllocateMemory = 37,
    SysMmapperMapMemory = 38,
    SysMmapperUnmapMemory = 39,
    SysMmapperFreeMemory = 40,
    SysTimeGetSystemTime = 41,
    SysInitializeTls = 42,
    CellGcmAddressToOffset = 43,
    CellGcmInitDefaultFifoMode = 44,
    CellGcmGetLabelAddress = 45,
    CellGcmMapEaIoAddress = 46,
    CellGcmGetControlRegister = 47,
    CellVideoOutGetState = 48,
    CellVideoOutGetResolution = 49,
    SysPpuThreadCreate = 50,
    CellGameBootCheck = 51,
    CellGameContentPermit = 52,
    CellGcmSetFlipCommand = 53,
    SysLwcondWait = 54,
    CellFsFstat = 55,
    CellGcmGetTiledPitchSize = 56,
    CellGcmMapMainMemory = 57,
    SysLwcondCreate = 58,
    SysLwcondSignal = 59,
    SysLwcondSignalAll = 60,
    CellGameGetParamString = 61,
    CellGameGetParamInt = 62,
    SysProcessIsStack = 63,
    CellSpursLFQueuePushBody = 64,
    CellGcmDefaultCallback = 65,
    CellSailGetFrameEos = 66,
    CellSaveDataAutoLoad2 = 67,
    CellSaveDataStep = 68,
    CellGcmSetFlipHandler = 69,
    CellGcmFlipHandlerReturn = 70,
    CellFsReaddir = 71,
    CellSpursJobChainAttributeInitialize = 72,
    CellSpursJobChainAttributeSetName = 73,
    CellSpursCreateJobChainWithAttribute = 74,
    CellSpursRunJobChain = 75,
    CellAudioCreateNotifyEventQueue = 76,
    CellAudioSetNotifyEventQueue = 77,
    CellAudioRemoveNotifyEventQueue = 78,
    CellAudioSetPortLevel = 79,
    CellAudioGetPortTimestamp = 80,
    CellAudioGetPortBlockTag = 81,
    CellAudioOutGetState = 82,
    CellAudioOutConfigure = 83,
    CellAudioOutGetSoundAvailability = 84,
    CellAudioOutGetConfiguration = 85,
    CellAudioOutGetDeviceInfo = 86,
    CellSpursCreateTaskset = 87,
    CellSpursCreateTasksetWithAttribute = 88,
    CellSpursTasksetAttributeInitialize = 89,
    CellSpursCreateTask = 90,
    CellSpursSendSignal = 91,
    CellSpursEventFlagInitialize = 92,
    CellSpursEventFlagWait = 93,
    CellGameDataCheck = 94,
    CellUserInfoGetList = 95,
    CellFsSdataOpen = 96,
    CellMsgDialogOpenErrorCode = 97,
    CellUserInfoGetStat = 98,
    CellFsGetFreeSize = 99,
    CellSpursTaskGetContextSaveAreaSize = 100,
    CellFsMkdir = 101,
    CellFsUnlink = 102,
    CellFsAllocateFileAreaWithoutZeroFill = 103,
    CellSpursWorkloadAttributeInitialize = 104,
    CellSpursWorkloadAttributeSetName = 105,
    CellSpursAddWorkloadWithAttribute = 106,
    CellSpursReadyCountStore = 107,
    CellSaveDataUserAutoLoad = 108,
    CellRtcGetCurrentClock = 109,
    CellRtcGetTimeT = 110,
    CellGcmGetTimeStamp = 111,
    CellSpursGetWorkloadInfo = 112,
    CellPadPeriphGetInfo = 113,
    CellNetCtlNetStartDialogLoadAsync = 114,
    SceNpManagerGetStatus = 115,
    SysNetErrnoLoc = 116,
    SysNetRecvFrom = 117,
    SceNpUtilCmpNpId = 118,
    CellNetCtlGetState = 119,
    CellNetCtlGetInfo = 120,
    SceNpManagerGetNpId = 121,
    SysNetSocket = 122,
    SysNetBind = 123,
    SysNetSendTo = 124,
    SysNetSocketSelect = 125,
    SysNetSocketClose = 126,
    SysSpuImageImport = 127,
    CellSpursEventFlagSet = 128,
    CellSpursTaskAttributeInitialize = 129,
    CellSpursCreateTaskWithAttribute = 130,
    CellSpursBarrierInitialize = 131,
    CellGcmSetUserHandler = 132,
    CellGcmUserHandlerReturn = 133,
    CellFsFtruncate = 134,
    CellFsFsync = 135,
    CellSaveDataListAutoLoad = 136,
}

impl HleFunction {
    pub fn from_syscall_num(num: u64) -> Option<Self> {
        if !(HLE_SYSCALL_BASE..HLE_UNRESOLVED_BASE).contains(&num) {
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
            28 => Some(Self::CellSysmoduleInitialize),
            29 => Some(Self::CellSysmoduleLoadModule),
            30 => Some(Self::CellSysmoduleUnloadModule),
            31 => Some(Self::CellSysmoduleIsLoaded),
            32 => Some(Self::SysPpuThreadGetId),
            33 => Some(Self::SysLwmutexCreate),
            34 => Some(Self::SysLwmutexDestroy),
            35 => Some(Self::SysLwmutexLock),
            36 => Some(Self::SysLwmutexUnlock),
            37 => Some(Self::SysMmapperAllocateMemory),
            38 => Some(Self::SysMmapperMapMemory),
            39 => Some(Self::SysMmapperUnmapMemory),
            40 => Some(Self::SysMmapperFreeMemory),
            41 => Some(Self::SysTimeGetSystemTime),
            42 => Some(Self::SysInitializeTls),
            43 => Some(Self::CellGcmAddressToOffset),
            44 => Some(Self::CellGcmInitDefaultFifoMode),
            45 => Some(Self::CellGcmGetLabelAddress),
            46 => Some(Self::CellGcmMapEaIoAddress),
            47 => Some(Self::CellGcmGetControlRegister),
            48 => Some(Self::CellVideoOutGetState),
            49 => Some(Self::CellVideoOutGetResolution),
            50 => Some(Self::SysPpuThreadCreate),
            51 => Some(Self::CellGameBootCheck),
            52 => Some(Self::CellGameContentPermit),
            53 => Some(Self::CellGcmSetFlipCommand),
            54 => Some(Self::SysLwcondWait),
            55 => Some(Self::CellFsFstat),
            56 => Some(Self::CellGcmGetTiledPitchSize),
            57 => Some(Self::CellGcmMapMainMemory),
            58 => Some(Self::SysLwcondCreate),
            59 => Some(Self::SysLwcondSignal),
            60 => Some(Self::SysLwcondSignalAll),
            61 => Some(Self::CellGameGetParamString),
            62 => Some(Self::CellGameGetParamInt),
            63 => Some(Self::SysProcessIsStack),
            64 => Some(Self::CellSpursLFQueuePushBody),
            65 => Some(Self::CellGcmDefaultCallback),
            66 => Some(Self::CellSailGetFrameEos),
            67 => Some(Self::CellSaveDataAutoLoad2),
            68 => Some(Self::CellSaveDataStep),
            69 => Some(Self::CellGcmSetFlipHandler),
            70 => Some(Self::CellGcmFlipHandlerReturn),
            71 => Some(Self::CellFsReaddir),
            72 => Some(Self::CellSpursJobChainAttributeInitialize),
            73 => Some(Self::CellSpursJobChainAttributeSetName),
            74 => Some(Self::CellSpursCreateJobChainWithAttribute),
            75 => Some(Self::CellSpursRunJobChain),
            76 => Some(Self::CellAudioCreateNotifyEventQueue),
            77 => Some(Self::CellAudioSetNotifyEventQueue),
            78 => Some(Self::CellAudioRemoveNotifyEventQueue),
            79 => Some(Self::CellAudioSetPortLevel),
            80 => Some(Self::CellAudioGetPortTimestamp),
            81 => Some(Self::CellAudioGetPortBlockTag),
            82 => Some(Self::CellAudioOutGetState),
            83 => Some(Self::CellAudioOutConfigure),
            84 => Some(Self::CellAudioOutGetSoundAvailability),
            85 => Some(Self::CellAudioOutGetConfiguration),
            86 => Some(Self::CellAudioOutGetDeviceInfo),
            87 => Some(Self::CellSpursCreateTaskset),
            88 => Some(Self::CellSpursCreateTasksetWithAttribute),
            89 => Some(Self::CellSpursTasksetAttributeInitialize),
            90 => Some(Self::CellSpursCreateTask),
            91 => Some(Self::CellSpursSendSignal),
            92 => Some(Self::CellSpursEventFlagInitialize),
            93 => Some(Self::CellSpursEventFlagWait),
            94 => Some(Self::CellGameDataCheck),
            95 => Some(Self::CellUserInfoGetList),
            96 => Some(Self::CellFsSdataOpen),
            97 => Some(Self::CellMsgDialogOpenErrorCode),
            98 => Some(Self::CellUserInfoGetStat),
            99 => Some(Self::CellFsGetFreeSize),
            100 => Some(Self::CellSpursTaskGetContextSaveAreaSize),
            101 => Some(Self::CellFsMkdir),
            102 => Some(Self::CellFsUnlink),
            103 => Some(Self::CellFsAllocateFileAreaWithoutZeroFill),
            104 => Some(Self::CellSpursWorkloadAttributeInitialize),
            105 => Some(Self::CellSpursWorkloadAttributeSetName),
            106 => Some(Self::CellSpursAddWorkloadWithAttribute),
            107 => Some(Self::CellSpursReadyCountStore),
            108 => Some(Self::CellSaveDataUserAutoLoad),
            109 => Some(Self::CellRtcGetCurrentClock),
            110 => Some(Self::CellRtcGetTimeT),
            111 => Some(Self::CellGcmGetTimeStamp),
            112 => Some(Self::CellSpursGetWorkloadInfo),
            113 => Some(Self::CellPadPeriphGetInfo),
            114 => Some(Self::CellNetCtlNetStartDialogLoadAsync),
            115 => Some(Self::SceNpManagerGetStatus),
            116 => Some(Self::SysNetErrnoLoc),
            117 => Some(Self::SysNetRecvFrom),
            118 => Some(Self::SceNpUtilCmpNpId),
            119 => Some(Self::CellNetCtlGetState),
            120 => Some(Self::CellNetCtlGetInfo),
            121 => Some(Self::SceNpManagerGetNpId),
            122 => Some(Self::SysNetSocket),
            123 => Some(Self::SysNetBind),
            124 => Some(Self::SysNetSendTo),
            125 => Some(Self::SysNetSocketSelect),
            126 => Some(Self::SysNetSocketClose),
            127 => Some(Self::SysSpuImageImport),
            128 => Some(Self::CellSpursEventFlagSet),
            129 => Some(Self::CellSpursTaskAttributeInitialize),
            130 => Some(Self::CellSpursCreateTaskWithAttribute),
            131 => Some(Self::CellSpursBarrierInitialize),
            132 => Some(Self::CellGcmSetUserHandler),
            133 => Some(Self::CellGcmUserHandlerReturn),
            134 => Some(Self::CellFsFtruncate),
            135 => Some(Self::CellFsFsync),
            136 => Some(Self::CellSaveDataListAutoLoad),
            _ => None,
        }
    }
}

pub struct HleRegistry {
    nid_to_stub: HashMap<(String, u32), u32>,
    nid_to_opd: HashMap<(String, u32), u32>,
    unresolved_names: Vec<(String, u32)>,
    next_stub_addr: u32,
    next_opd_addr: u32,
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
            nid_to_opd: HashMap::new(),
            unresolved_names: Vec::new(),
            next_stub_addr: HLE_STUB_PAGE,
            next_opd_addr: HLE_OPD_PAGE,
        }
    }

    pub fn install_default_stubs(&mut self, mem: &MemoryBus) -> Result<(), MemoryError> {
        if !mem.is_mapped(HLE_STUB_PAGE, PAGE_SIZE) {
            mem.map_region(HLE_STUB_PAGE, PAGE_SIZE)?;
        }
        if !mem.is_mapped(HLE_OPD_PAGE, PAGE_SIZE) {
            mem.map_region(HLE_OPD_PAGE, PAGE_SIZE)?;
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
            ("cellAudio", 0x04AF_134E, HleFunction::CellAudioCreateNotifyEventQueue),
            ("cellAudio", 0x377E_0CD9, HleFunction::CellAudioSetNotifyEventQueue),
            ("cellAudio", 0xFF36_26FD, HleFunction::CellAudioRemoveNotifyEventQueue),
            ("cellAudio", 0x56AD_C10A, HleFunction::CellAudioSetPortLevel),
            ("cellAudio", 0x4109_D08C, HleFunction::CellAudioGetPortTimestamp),
            ("cellAudio", 0xE404_6AFE, HleFunction::CellAudioGetPortBlockTag),
            ("cellSysutil", 0x9380_13A0, HleFunction::CellAudioOutGetState),
            ("cellSysutil", 0xC01B_4E7C, HleFunction::CellAudioOutConfigure),
            ("cellSysutil", 0x4692_AB35, HleFunction::CellAudioOutGetSoundAvailability),
            ("cellSysutil", 0xF4E3_CAA0, HleFunction::CellAudioOutGetConfiguration),
            ("cellSysutil", 0xE7FA_820B, HleFunction::CellAudioOutGetDeviceInfo),
            ("cellSpurs", 0x52CC_6C82, HleFunction::CellSpursCreateTaskset),
            ("cellSpurs", 0x1656_D49F, HleFunction::CellSpursCreateTasksetWithAttribute),
            ("cellSpurs", 0xC109_31CB, HleFunction::CellSpursCreateTasksetWithAttribute),
            ("cellSpurs", 0x1639_4A4E, HleFunction::CellSpursTasksetAttributeInitialize),
            ("cellSpurs", 0xBEB6_00AC, HleFunction::CellSpursCreateTask),
            ("cellSpurs", 0xE0A6_DBE4, HleFunction::CellSpursSendSignal),
            ("cellSpurs", 0x5EF9_6465, HleFunction::CellSpursEventFlagInitialize),
            ("cellSpurs", 0x3735_23D4, HleFunction::CellSpursEventFlagWait),
            ("cellSysutil", 0x40E8_95D3, HleFunction::CellSysutilGetSystemParamInt),
            ("cellSysmodule", 0x63CA_D10C, HleFunction::CellSysmoduleInitialize),
            ("cellSysmodule", 0x3226_7A31, HleFunction::CellSysmoduleLoadModule),
            ("cellSysmodule", 0x112A_5EE9, HleFunction::CellSysmoduleUnloadModule),
            ("cellSysmodule", 0x5A59_E258, HleFunction::CellSysmoduleIsLoaded),
            ("sysPrxForUser", 0x350D_454E, HleFunction::SysPpuThreadGetId),
            ("sysPrxForUser", 0x2F85_C0EF, HleFunction::SysLwmutexCreate),
            ("sysPrxForUser", 0xC347_6D0C, HleFunction::SysLwmutexDestroy),
            ("sysPrxForUser", 0x1573_DC3F, HleFunction::SysLwmutexLock),
            ("sysPrxForUser", 0x1BC2_00F4, HleFunction::SysLwmutexUnlock),
            ("sysPrxForUser", 0xB257_540B, HleFunction::SysMmapperAllocateMemory),
            ("sysPrxForUser", 0xDC57_8057, HleFunction::SysMmapperMapMemory),
            ("sysPrxForUser", 0x4643_BA6E, HleFunction::SysMmapperUnmapMemory),
            ("sysPrxForUser", 0x409A_D939, HleFunction::SysMmapperFreeMemory),
            ("sysPrxForUser", 0x8461_E528, HleFunction::SysTimeGetSystemTime),
            ("sysPrxForUser", 0x7446_80A2, HleFunction::SysInitializeTls),
            ("cellGcmSys", 0x21AC_3697, HleFunction::CellGcmAddressToOffset),
            ("cellGcmSys", 0xCAAB_D992, HleFunction::CellGcmInitDefaultFifoMode),
            ("cellGcmSys", 0xF801_96C1, HleFunction::CellGcmGetLabelAddress),
            ("cellGcmSys", 0x6344_1CB4, HleFunction::CellGcmMapEaIoAddress),
            ("cellGcmSys", 0x8572_BCE2, HleFunction::CellGcmGetControlRegister),
            ("cellSysutil", 0x8875_72D5, HleFunction::CellVideoOutGetState),
            ("cellSysutil", 0xE558_748D, HleFunction::CellVideoOutGetResolution),
            ("sysPrxForUser", 0x24A1_EA07, HleFunction::SysPpuThreadCreate),
            ("cellGame", 0xF526_39EA, HleFunction::CellGameBootCheck),
            ("cellGame", 0x70AC_EC67, HleFunction::CellGameContentPermit),
            ("cellGcmSys", 0x2139_7818, HleFunction::CellGcmSetFlipCommand),
            ("cellGcmSys", 0xA547_ADDE, HleFunction::CellGcmGetControlRegister),
            ("sysPrxForUser", 0x2A6D_9D51, HleFunction::SysLwcondWait),
            ("sys_fs", 0xEF3E_FA34, HleFunction::CellFsFstat),
            ("cellFs", 0xEF3E_FA34, HleFunction::CellFsFstat),
            ("cellGcmSys", 0x055B_D74D, HleFunction::CellGcmGetTiledPitchSize),
            ("cellGcmSys", 0xA114_EC67, HleFunction::CellGcmMapMainMemory),
            ("sysPrxForUser", 0xDA0E_B71A, HleFunction::SysLwcondCreate),
            ("sysPrxForUser", 0xEF87_A695, HleFunction::SysLwcondSignal),
            ("sysPrxForUser", 0xE9A1_BD84, HleFunction::SysLwcondSignalAll),
            ("cellGame", 0x3A5D_726A, HleFunction::CellGameGetParamString),
            ("cellGame", 0xB7A4_5CAF, HleFunction::CellGameGetParamInt),
            ("sysPrxForUser", 0x4F71_72C9, HleFunction::SysProcessIsStack),
            ("cellSpurs", 0x8A85_674D, HleFunction::CellSpursLFQueuePushBody),
            ("cellGcmSys", 0xFFFF_0001, HleFunction::CellGcmDefaultCallback),
            ("cellSail", 0x0247_C69E, HleFunction::CellSailGetFrameEos),
            ("cellSail", 0x7EB8_D6B5, HleFunction::CellSailGetFrameEos),
            ("cellSysutil", 0xFBD5_C856, HleFunction::CellSaveDataAutoLoad2),
            ("cellSysutil", 0x8B7E_D64B, HleFunction::CellSaveDataAutoLoad2), // cellSaveDataAutoSave2
            // Real PS3 Sony PRX export name for cellFs* is "sys_fs"
            ("sys_fs", 0x718B_F5F8, HleFunction::CellFsOpen),
            ("sys_fs", 0x4D5F_F8E2, HleFunction::CellFsRead),
            ("sys_fs", 0xECDC_F2AB, HleFunction::CellFsWrite),
            ("sys_fs", 0x2CB5_1F0D, HleFunction::CellFsClose),
            ("sys_fs", 0xA397_D042, HleFunction::CellFsLseek),
            ("sys_fs", 0x7DE6_DCED, HleFunction::CellFsStat),
            ("cellSysutil", 0xFFFF_0002, HleFunction::CellSaveDataStep),
            ("cellSail", 0x34EC_C1B9, HleFunction::CellSailGetFrameEos),
            ("cellGcmSys", 0xA41E_F7E8, HleFunction::CellGcmSetFlipHandler),
            ("cellGcmSys", 0xFFFF_0003, HleFunction::CellGcmFlipHandlerReturn),
            ("sys_fs", 0x5C74_903D, HleFunction::CellFsReaddir),
            ("cellSpurs", 0x3548_F483, HleFunction::CellSpursJobChainAttributeInitialize),
            ("cellSpurs", 0x9FEF_70C2, HleFunction::CellSpursJobChainAttributeSetName),
            ("cellSpurs", 0x303C_19CD, HleFunction::CellSpursCreateJobChainWithAttribute),
            ("cellSpurs", 0xF317_31BB, HleFunction::CellSpursRunJobChain),
            ("cellGame", 0xDB98_19F3, HleFunction::CellGameDataCheck),
            ("cellUserInfo", 0xC55E_338B, HleFunction::CellUserInfoGetList),
            ("sys_fs", 0xB184_0B53, HleFunction::CellFsSdataOpen),
            ("cellSysutil", 0x3E22_CB4B, HleFunction::CellMsgDialogOpenErrorCode),
            ("cellUserInfo", 0x2B76_1140, HleFunction::CellUserInfoGetStat),
            ("sys_fs", 0xAA3B_4BCD, HleFunction::CellFsGetFreeSize),
            ("cellSpurs", 0x9034_E538, HleFunction::CellSpursTaskGetContextSaveAreaSize),
            ("sys_fs", 0xBA90_1FE6, HleFunction::CellFsMkdir),
            ("sys_fs", 0x7F46_77A8, HleFunction::CellFsUnlink),
            ("sys_fs", 0x7A03_29A1, HleFunction::CellFsAllocateFileAreaWithoutZeroFill),
            ("sys_fs", 0x0E29_39E5, HleFunction::CellFsFtruncate),
            ("sys_fs", 0x967A_162B, HleFunction::CellFsFsync),
            ("cellSpurs", 0x1D46_FEDF, HleFunction::CellSpursCreateTaskWithAttribute),
            ("cellSpurs", 0xB847_4EFF, HleFunction::CellSpursTaskAttributeInitialize),
            ("cellSpurs", 0xEFEB_2679, HleFunction::CellSpursWorkloadAttributeInitialize),
            ("cellSpurs", 0x4A5E_AB63, HleFunction::CellSpursWorkloadAttributeSetName),
            ("cellSpurs", 0xC015_8D8B, HleFunction::CellSpursAddWorkloadWithAttribute),
            ("cellSpurs", 0xF843_818D, HleFunction::CellSpursReadyCountStore),
            ("cellSysutil", 0xCDC6_AEFD, HleFunction::CellSaveDataUserAutoLoad),
            ("cellSysutil", 0x52AA_C4FA, HleFunction::CellSaveDataUserAutoLoad), // cellSaveDataUserAutoSave
            ("cellSysutil", 0x2142_5307, HleFunction::CellSaveDataListAutoLoad), // cellSaveDataListAutoLoad
            ("cellRtc", 0x32C9_41CF, HleFunction::CellRtcGetCurrentClock),
            ("cellRtc", 0x2CCE_9CF5, HleFunction::CellRtcGetCurrentClock), // cellRtcGetCurrentClockLocalTime
            ("cellRtc", 0xCB90_C761, HleFunction::CellRtcGetTimeT),
            ("cellGcmSys", 0x5A41_C10F, HleFunction::CellGcmGetTimeStamp),
            ("cellSpurs", 0x4E15_3E3E, HleFunction::CellSpursGetWorkloadInfo),
            ("sys_io", 0x4CC9_B68D, HleFunction::CellPadPeriphGetInfo),
            ("cellNetCtl", 0x0445_9230, HleFunction::CellNetCtlNetStartDialogLoadAsync),
            ("sceNp", 0xA7BF_F757, HleFunction::SceNpManagerGetStatus),
            ("sys_net", 0x6005_CDE1, HleFunction::SysNetErrnoLoc),
            ("sys_net", 0x1F95_3B9F, HleFunction::SysNetRecvFrom),
            ("sceNp", 0xD208_F91D, HleFunction::SceNpUtilCmpNpId),
            ("cellNetCtl", 0x8B3E_BA69, HleFunction::CellNetCtlGetState),
            ("cellNetCtl", 0x1E58_5B5D, HleFunction::CellNetCtlGetInfo),
            ("sceNp", 0xFE37_A7F4, HleFunction::SceNpManagerGetNpId),
            ("sceNp", 0xCE81_C7F0, HleFunction::SceNpManagerGetNpId), // sceNpManagerGetOnlineName (offline)
            ("sys_net", 0x9C05_6962, HleFunction::SysNetSocket),       // socket
            ("sys_net", 0xB0A5_9804, HleFunction::SysNetBind),         // bind
            ("sys_net", 0x9647_570B, HleFunction::SysNetSendTo),       // sendto
            ("sys_net", 0x3F09_E20A, HleFunction::SysNetSocketSelect), // socketselect
            ("sys_net", 0x71F4_C717, HleFunction::SysNetSocketClose),  // socketclose
            ("sysPrxForUser", 0xEBE5_F72F, HleFunction::SysSpuImageImport),
            ("cellSpurs", 0xF550_7729, HleFunction::CellSpursEventFlagSet),
            ("cellSpurs", 0x7FDF_4FEF, HleFunction::CellSpursBarrierInitialize),
            ("cellGcmSys", 0x06ED_EA9E, HleFunction::CellGcmSetUserHandler),
            ("cellGcmSys", 0xFFFF_0004, HleFunction::CellGcmUserHandlerReturn),
        ];
        for &(module, nid, func) in defaults {
            self.install_stub(mem, module, nid, HLE_SYSCALL_BASE + func as u64)?;
        }
        Ok(())
    }

    fn install_stub(
        &mut self,
        mem: &MemoryBus,
        module: &str,
        nid: u32,
        sc_num_u64: u64,
    ) -> Result<(u32, u32), MemoryError> {
        let addr = self.next_stub_addr;
        let opd_addr = self.next_opd_addr;
        self.next_stub_addr += 16;
        self.next_opd_addr += 8;

        let sc_num = sc_num_u64 as u32;
        let hi = ((sc_num >> 16) & 0xFFFF) as u32;
        let lo = (sc_num & 0xFFFF) as u32;

        let lis_r11 = (15u32 << 26) | (11 << 21) | hi;
        let ori_r11 = (24u32 << 26) | (11 << 21) | (11 << 16) | lo;
        let sc = 0x4400_0002u32;
        let blr = 0x4E80_0020u32;

        mem.write_u32(addr, lis_r11)?;
        mem.write_u32(addr + 4, ori_r11)?;
        mem.write_u32(addr + 8, sc)?;
        mem.write_u32(addr + 12, blr)?;

        // 32-bit PS3 OPD entry `{ u32 entry_pc, u32 toc }` for `.sceStub.text` trampolines
        mem.write_u32(opd_addr, addr)?;
        mem.write_u32(opd_addr + 4, 0)?;

        self.nid_to_stub.insert((module.to_owned(), nid), addr);
        self.nid_to_opd.insert((module.to_owned(), nid), opd_addr);
        Ok((addr, opd_addr))
    }

    pub fn lookup_stub_addr(&self, module: &str, nid: u32) -> Option<u32> {
        self.nid_to_stub.get(&(module.to_owned(), nid)).copied()
    }

    pub fn lookup_opd_addr(&self, module: &str, nid: u32) -> Option<u32> {
        self.nid_to_opd.get(&(module.to_owned(), nid)).copied()
    }

    /// Allocates a diagnostic fallback stub for an unresolved NID so games log the missing
    /// symbol and continue cleanly instead of jumping to address 0.
    pub fn register_unresolved_stub(
        &mut self,
        mem: &MemoryBus,
        module: &str,
        nid: u32,
    ) -> Result<u32, MemoryError> {
        if let Some(opd) = self.lookup_opd_addr(module, nid) {
            return Ok(opd);
        }
        let idx = self.unresolved_names.len() as u64;
        self.unresolved_names.push((module.to_owned(), nid));
        let (_, opd_addr) = self.install_stub(mem, module, nid, HLE_UNRESOLVED_BASE + idx)?;
        Ok(opd_addr)
    }

    pub fn lookup_unresolved(&self, sc_num: u64) -> Option<(&str, u32)> {
        if sc_num < HLE_UNRESOLVED_BASE {
            return None;
        }
        let idx = (sc_num - HLE_UNRESOLVED_BASE) as usize;
        self.unresolved_names
            .get(idx)
            .map(|(m, n)| (m.as_str(), *n))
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
