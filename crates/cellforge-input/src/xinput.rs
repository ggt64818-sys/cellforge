//! Native Windows XInput driver for Xbox 360 / Xbox One / Xbox Series controllers.
//!
//! Dynamically loads `xinput1_4.dll` (with fallback to `xinput1_3.dll` and `xinput9_1_0.dll`)
//! so zero external crates or SDK link libraries are required.

use crate::{buttons, InputManager};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XInputGamepad {
    pub w_buttons: u16,
    pub b_left_trigger: u8,
    pub b_right_trigger: u8,
    pub s_thumb_lx: i16,
    pub s_thumb_ly: i16,
    pub s_thumb_rx: i16,
    pub s_thumb_ry: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XInputState {
    dw_packet_number: u32,
    gamepad: XInputGamepad,
}

type XInputGetStateFn = unsafe extern "system" fn(u32, *mut XInputState) -> u32;

const ERROR_SUCCESS: u32 = 0;

// XInput digital button bitmasks
const XINPUT_DPAD_UP: u16 = 0x0001;
const XINPUT_DPAD_DOWN: u16 = 0x0002;
const XINPUT_DPAD_LEFT: u16 = 0x0004;
const XINPUT_DPAD_RIGHT: u16 = 0x0008;
const XINPUT_START: u16 = 0x0010;
const XINPUT_BACK: u16 = 0x0020;
const XINPUT_LEFT_THUMB: u16 = 0x0040;
const XINPUT_RIGHT_THUMB: u16 = 0x0080;
const XINPUT_LEFT_SHOULDER: u16 = 0x0100;
const XINPUT_RIGHT_SHOULDER: u16 = 0x0200;
const XINPUT_A: u16 = 0x1000;
const XINPUT_B: u16 = 0x2000;
const XINPUT_X: u16 = 0x4000;
const XINPUT_Y: u16 = 0x8000;

const TRIGGER_THRESHOLD: u8 = 30;
const STICK_DEADZONE: i32 = 4800; // ~15% deadzone

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut core::ffi::c_void;
    fn GetProcAddress(
        h_module: *mut core::ffi::c_void,
        lp_proc_name: *const u8,
    ) -> *const core::ffi::c_void;
}

/// Converts a signed XInput thumbstick axis (`-32768..=32767`) with deadzone into
/// PS3 DualShock 3 `0x00..=0xFF` (`0x80` = center). Set `invert = true` for Y axes
/// (XInput `+32767` = Up, PS3 `0x00` = Up).
#[inline]
pub fn map_thumb_axis(raw: i16, invert: bool) -> u16 {
    let v = i32::from(raw);
    if v.abs() < STICK_DEADZONE {
        return 0x80;
    }
    let norm = if v > 0 {
        ((v - STICK_DEADZONE) as f32) / ((32767 - STICK_DEADZONE) as f32)
    } else {
        ((v + STICK_DEADZONE) as f32) / ((32768 - STICK_DEADZONE) as f32)
    };
    let oriented = if invert { -norm } else { norm };
    ((oriented * 127.5 + 128.0).clamp(0.0, 255.0)) as u16
}

/// Maps an `XInputGamepad` snapshot into PS3 `(digital1, digital2, lx, ly, rx, ry)`.
pub fn map_xinput_to_ps3(gp: &XInputGamepad) -> (u16, u16, u16, u16, u16, u16) {
    let b = gp.w_buttons;
    let mut d1 = 0u16;
    if (b & XINPUT_BACK) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_SELECT;
    }
    if (b & XINPUT_LEFT_THUMB) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_L3;
    }
    if (b & XINPUT_RIGHT_THUMB) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_R3;
    }
    if (b & XINPUT_START) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_START;
    }
    if (b & XINPUT_DPAD_UP) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_UP;
    }
    if (b & XINPUT_DPAD_RIGHT) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_RIGHT;
    }
    if (b & XINPUT_DPAD_DOWN) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_DOWN;
    }
    if (b & XINPUT_DPAD_LEFT) != 0 {
        d1 |= buttons::CELL_PAD_CTRL_LEFT;
    }

    let mut d2 = 0u16;
    if gp.b_left_trigger > TRIGGER_THRESHOLD {
        d2 |= buttons::CELL_PAD_CTRL_L2;
    }
    if gp.b_right_trigger > TRIGGER_THRESHOLD {
        d2 |= buttons::CELL_PAD_CTRL_R2;
    }
    if (b & XINPUT_LEFT_SHOULDER) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_L1;
    }
    if (b & XINPUT_RIGHT_SHOULDER) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_R1;
    }
    if (b & XINPUT_Y) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_TRIANGLE;
    }
    if (b & XINPUT_B) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_CIRCLE;
    }
    if (b & XINPUT_A) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_CROSS;
    }
    if (b & XINPUT_X) != 0 {
        d2 |= buttons::CELL_PAD_CTRL_SQUARE;
    }

    let lx = map_thumb_axis(gp.s_thumb_lx, false);
    let ly = map_thumb_axis(gp.s_thumb_ly, true);
    let rx = map_thumb_axis(gp.s_thumb_rx, false);
    let ry = map_thumb_axis(gp.s_thumb_ry, true);

    (d1, d2, lx, ly, rx, ry)
}

pub struct XInputPoller {
    get_state: Option<XInputGetStateFn>,
    was_connected: [bool; 4],
}

impl Default for XInputPoller {
    fn default() -> Self {
        Self::new()
    }
}

impl XInputPoller {
    pub fn new() -> Self {
        #[cfg(windows)]
        let get_state = unsafe {
            const DLLS: [&[u8]; 3] = [
                b"xinput1_4.dll\0",
                b"xinput1_3.dll\0",
                b"xinput9_1_0.dll\0",
            ];
            let mut found = None;
            for dll in DLLS {
                let h = LoadLibraryA(dll.as_ptr());
                if !h.is_null() {
                    let proc = GetProcAddress(h, b"XInputGetState\0".as_ptr());
                    if !proc.is_null() {
                        found = Some(std::mem::transmute::<
                            *const core::ffi::c_void,
                            XInputGetStateFn,
                        >(proc));
                        break;
                    }
                }
            }
            found
        };
        #[cfg(not(windows))]
        let get_state = None;

        Self {
            get_state,
            was_connected: [false; 4],
        }
    }

    /// Polls up to 4 Xbox controllers via XInput and updates `InputManager`.
    /// Returns the number of currently connected Xbox controllers.
    pub fn poll(&mut self, input: &InputManager) -> u32 {
        let Some(get_state) = self.get_state else {
            return 0;
        };
        let mut connected = 0u32;
        for port in 0..4usize {
            let mut st = XInputState::default();
            let res = unsafe { get_state(port as u32, &mut st) };
            if res == ERROR_SUCCESS {
                connected += 1;
                self.was_connected[port] = true;
                let (d1, d2, lx, ly, rx, ry) = map_xinput_to_ps3(&st.gamepad);
                input.set_gamepad_state(port, true, d1, d2, lx, ly, rx, ry);
            } else if self.was_connected[port] {
                self.was_connected[port] = false;
                // Keep port 0 connected for keyboard fallback; disconnect ports 1..3
                input.set_gamepad_state(port, port == 0, 0, 0, 0x80, 0x80, 0x80, 0x80);
            }
        }
        connected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_xbox_to_ps3_buttons_triggers_and_sticks() {
        let gp = XInputGamepad {
            w_buttons: XINPUT_A | XINPUT_Y | XINPUT_LEFT_SHOULDER | XINPUT_START | XINPUT_DPAD_RIGHT,
            b_left_trigger: 200,
            b_right_trigger: 10, // below threshold
            s_thumb_lx: 32767,   // full right -> 0xFF
            s_thumb_ly: 32767,   // full up -> 0x00 (PS3 Y is inverted!)
            s_thumb_rx: 1000,    // inside deadzone -> 0x80
            s_thumb_ry: -32768,  // full down -> 0xFF
        };
        let (d1, d2, lx, ly, rx, ry) = map_xinput_to_ps3(&gp);
        assert_eq!(d1, buttons::CELL_PAD_CTRL_START | buttons::CELL_PAD_CTRL_RIGHT);
        assert_eq!(
            d2,
            buttons::CELL_PAD_CTRL_CROSS
                | buttons::CELL_PAD_CTRL_TRIANGLE
                | buttons::CELL_PAD_CTRL_L1
                | buttons::CELL_PAD_CTRL_L2
        );
        assert_eq!(lx, 0xFF);
        assert_eq!(ly, 0x00);
        assert_eq!(rx, 0x80);
        assert_eq!(ry, 0xFF);
    }
}
