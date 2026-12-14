//! Mouse and keyboard as a pad, from `bindings.ini` (`LARP_MNK_BINDINGS`,
//! the file's path; unset or a file that does not read: off). Ported from
//! Darner's `mnk.rs` (v2026.12.04.01): keys and mouse buttons press the
//! pad's buttons, triggers and left stick as the file binds them; the
//! mouse's motion is the right stick (the cursor kept at the window's
//! centre and hidden while the game window has the focus); each wheel notch
//! is a short press of `WheelUp` or `WheelDown`.
//!
//! Keys are read from the keyboard state the poll already has, so the F10
//! menu, which takes the keys while open, takes these too; the mouse's look
//! rests while it is open.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

use super::menumouse::UiMode;
use super::taps::Taps;
use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER, RIGHT_STICK, UP,
    VIEW, X, Y,
};
use crate::native_actions::{PadLayout, StickContext};
use crate::vehicle::{AutoCenterMode, Seat};

/// The settings menu (F10) takes the input: the mouse rests and the cursor
/// is left free. Set by the poll (`menu_input`).
pub(super) static MENU_OPEN: AtomicBool = AtomicBool::new(false);
// Native actions poll virtual keys separately from GameInput's filtered list.
pub(crate) static CLOSING_INPUTS: AtomicU32 = AtomicU32::new(0);

pub(crate) fn closing_key(vk: u8, closing: u32) -> bool {
    match vk {
        0x79 => closing & crate::settings::TOGGLE != 0,
        0x1b => closing & crate::settings::BACK != 0,
        _ => false,
    }
}

/// `F5` toggles Force On-Foot Mode live (disables vehicle/aircraft overrides).
static FORCE_ON_FOOT_MODE: AtomicBool = AtomicBool::new(false);
/// `F6` toggles manual cursor unlock so the player can free the mouse anytime.
static USER_UNLOCKED: AtomicBool = AtomicBool::new(false);
/// True while `F10 -> Controls` is listening for the next key or Mouse1..Mouse5 click.
static REBIND_CAPTURING: AtomicBool = AtomicBool::new(false);
/// Captures a Mouse1..Mouse5 click (VK 1, 2, 4, 5, 6) during `REBIND_CAPTURING`.
static REBIND_MOUSE_VK: AtomicU8 = AtomicU8::new(0);
/// Monotonic revision incremented on every live edit to `bindings.ini`.
static CONFIG_REV: AtomicU64 = AtomicU64::new(1);

pub(crate) fn set_capturing_rebind(on: bool) {
    REBIND_CAPTURING.store(on, Release);
    REBIND_MOUSE_VK.store(0, Relaxed);
}

pub(crate) fn take_rebind_mouse_vk() -> Option<u8> {
    match REBIND_MOUSE_VK.swap(0, Acquire) {
        0 => None,
        vk => Some(vk),
    }
}

/// Whether `vk` names a mouse button (`Mouse1`..`Mouse5` are the virtual
/// keys 1, 2, 4, 5 and 6).
pub(crate) fn is_mouse_button(vk: u8) -> bool {
    matches!(vk, 1 | 2 | 4..=6)
}

// Keep down edges separately for the 8 ms pad poll and the title's native
// vehicle aim update. A release between reads only clears the held bit.
const PAD_PRESS: u32 = 8;
const AIM_PRESS: u32 = 16;
// Keep a short, per-button deadline for clicks across hitches (#532).
// A stale click must not affect the next scene, while a hold has no deadline.
const TAP_KEEP_US: u64 = 500_000;

#[derive(Default)]
struct MouseButtons {
    bits: AtomicU32,
    pressed_at: [AtomicU64; 7],
    focus_lost: AtomicBool,
}

static LATCHED: MouseButtons = MouseButtons {
    bits: AtomicU32::new(0),
    pressed_at: [const { AtomicU64::new(0) }; 7],
    focus_lost: AtomicBool::new(false),
};

impl MouseButtons {
    fn note(&self, vk: u8, held: bool, now: u64) {
        let bit = 1u32 << vk;
        if held {
            self.pressed_at[usize::from(vk)].store(now, Relaxed);
            self.bits.fetch_or(bit | (bit << PAD_PRESS) | (bit << AIM_PRESS), Release);
        } else {
            self.bits.fetch_and(!bit, Relaxed);
        }
    }

    fn take(&self, shift: u32, now: u64) -> u32 {
        let bits = self.bits.fetch_and(!(0xff << shift), Acquire);
        let mut held = bits & 0xff;
        let mut pending = (bits >> shift) & 0xff & !held;
        while pending != 0 {
            let vk = pending.trailing_zeros() as usize;
            if now.saturating_sub(self.pressed_at[vk].load(Relaxed)) <= TAP_KEEP_US {
                held |= 1 << vk;
            }
            pending &= pending - 1;
        }
        held
    }

    /// A release outside the client area may never reach the window (#1125,
    /// Kal0s-design). Reconcile holds for both readers with the pad poll's
    /// existing physical sample. Each reader still owns its unread clicks.
    fn poll_pad(&self, physical: u32, now: u64) -> u32 {
        self.bits.fetch_and(!0xff | physical, Relaxed);
        physical | self.take(PAD_PRESS, now)
    }

    fn clear(&self) {
        self.bits.store(0, Relaxed);
    }

    fn lose_focus(&self) {
        self.clear();
        self.focus_lost.store(true, Release);
    }
}

pub(crate) fn take_aim_presses() -> u32 {
    LATCHED.take(AIM_PRESS, super::now())
}

/// Forgets every button: the focus is gone, so no button-up is coming.
pub(crate) fn forget_buttons() {
    LATCHED.clear();
}

/// A mouse button's message: its virtual key and whether it went down.
fn button_message(message: u32, wparam: usize) -> Option<(u8, bool)> {
    Some(match message {
        wm::WM_LBUTTONDOWN => (1u8, true),
        wm::WM_LBUTTONUP => (1u8, false),
        wm::WM_RBUTTONDOWN => (2, true),
        wm::WM_RBUTTONUP => (2, false),
        wm::WM_MBUTTONDOWN => (4, true),
        wm::WM_MBUTTONUP => (4, false),
        // The high word of `wparam`: XBUTTON1 is Mouse4, XBUTTON2 Mouse5.
        wm::WM_XBUTTONDOWN | wm::WM_XBUTTONUP => {
            let which = ((wparam >> 16) & 0xffff) as u16;
            (if which == 2 { 6 } else { 5 }, message == wm::WM_XBUTTONDOWN)
        }
        _ => return None,
    })
}

// This branch consumes the window message before note_button. Keep the
// click out of gameplay even if F10 closes the menu while it is still down.
fn rebind_button(message: u32, wparam: usize, swallowed: &AtomicU32, captured: &AtomicU8) -> bool {
    let Some((vk, true)) = button_message(message, wparam) else {
        return false;
    };
    swallowed.fetch_or(1 << vk, Relaxed);
    captured.store(vk, Release);
    true
}

/// A mouse message from the window's loop. Returns whether it was a button's.
pub(crate) fn note_button(message: u32, wparam: usize) -> bool {
    let Some((vk, held)) = button_message(message, wparam) else {
        return false;
    };
    if held && (MENU_OPEN.load(Relaxed) || larp_gpu::pipeline::holding_input()) {
        // The menu or hold may end before the next poll sees this press.
        SWALLOWED.fetch_or(1 << vk, Relaxed);
        return true;
    }
    LATCHED.note(vk, held, super::now());
    if !held {
        SWALLOWED.fetch_and(!(1 << vk), Relaxed);
    }
    true
}

const BUTTONS: &[(&str, u32)] = &[
    ("A", A),
    ("B", B),
    ("X", X),
    ("Y", Y),
    ("LB", LEFT_SHOULDER),
    ("RB", RIGHT_SHOULDER),
    ("LS", LEFT_STICK),
    ("RS", RIGHT_STICK),
    ("Menu", MENU),
    ("View", VIEW),
    ("DpadUp", UP),
    ("DpadDown", DOWN),
    ("DpadLeft", LEFT),
    ("DpadRight", RIGHT),
];
/// Triggers, movement, look and the two aircraft pitch directions.
const AXES: [&str; 12] = [
    "LT", "RT", "MoveLeft", "MoveRight", "MoveDown", "MoveUp", "LookLeft", "LookRight", "LookDown", "LookUp",
    "AircraftPitchForward", "AircraftPitchBack",
];

/// The wheel as two pseudo virtual keys (0x0E and 0x0F are unassigned).
const WHEEL_UP: u8 = 0x0E;
const WHEEL_DOWN: u8 = 0x0F;
/// One notch, as `WM_MOUSEWHEEL` counts.
const WHEEL_DELTA: i32 = 120;
/// A notch presses its key this long, then lets go this long.
const WHEEL_PULSE_MS: u64 = 70;
const WHEEL_GAP_MS: u64 = 40;
/// Notches waiting, at most.
const WHEEL_QUEUE_MAX: usize = 16;

/// Wheel deltas as presses: each whole notch one short press, one after
/// another.
#[derive(Default)]
struct Wheel {
    /// Delta short of a whole notch.
    rest: i32,
    queue: VecDeque<u8>,
    /// The key being pressed, and until when (ms).
    now: Option<(u8, u64)>,
    /// No new press before this (ms).
    free_at: u64,
}

impl Wheel {
    /// A delta (positive: up); a turn the other way drops what was left.
    fn scroll(&mut self, delta: i32) {
        if delta != 0 && self.rest != 0 && (delta < 0) != (self.rest < 0) {
            self.rest = 0;
        }
        self.rest = self.rest.saturating_add(delta);
        let key = if self.rest > 0 { WHEEL_UP } else { WHEEL_DOWN };
        let n = (self.rest / WHEEL_DELTA).unsigned_abs() as usize;
        self.rest %= WHEEL_DELTA;
        for _ in 0..n {
            if self.queue.len() < WHEEL_QUEUE_MAX {
                self.queue.push_back(key);
            }
        }
    }

    /// The pseudo key pressed at `ms`, if any.
    fn poll(&mut self, ms: u64) -> Option<u8> {
        if let Some((key, until)) = self.now {
            if ms < until {
                return Some(key);
            }
            self.now = None;
            self.free_at = until + WHEEL_GAP_MS;
        }
        if ms >= self.free_at
            && let Some(key) = self.queue.pop_front()
        {
            self.now = Some((key, ms + WHEEL_PULSE_MS));
            return Some(key);
        }
        None
    }
}

fn wheel() -> MutexGuard<'static, Wheel> {
    static WHEEL: OnceLock<Mutex<Wheel>> = OnceLock::new();
    WHEEL.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// A `WM_MOUSEWHEEL` delta from the window procedure: counted while mouse
/// and keyboard is on, the window has the focus and F10 is closed.
pub(crate) fn wheel_scroll(hwnd: HWND, delta: i32) {
    if enabled() && !MENU_OPEN.load(Relaxed) && unsafe { wm::GetForegroundWindow() } == hwnd {
        wheel().scroll(delta);
        crate::native_actions::note_wheel(delta);
    }
}

/// True while mouse button `vk` (`1..=6`) is held in-world (combining `WM_*BUTTONDOWN`
/// latching with live `GetAsyncKeyState` while respecting `SWALLOWED`, a click
/// that brought the window to the front (`FOCUS_CLICK`) and UI focus).
pub(crate) fn mouse_button_held(vk: u8, presses: u32) -> bool {
    if !is_mouse_button(vk) || MENU_OPEN.load(Relaxed) || crate::mouselook::ui_mode() != UiMode::None {
        return false;
    }
    if larp_gpu::pipeline::holding_input() || ignored_buttons() & (1 << vk) != 0 {
        return false;
    }
    // SAFETY: plain Win32 query.
    (presses | LATCHED.bits.load(Relaxed)) & (1 << vk) != 0 || unsafe { GetAsyncKeyState(i32::from(vk)) } < 0
}

pub(crate) fn force_on_foot_mode() -> bool {
    FORCE_ON_FOOT_MODE.load(Relaxed)
}

pub(crate) fn user_unlocked() -> bool {
    USER_UNLOCKED.load(Relaxed)
}

pub(crate) fn menu_open() -> bool {
    MENU_OPEN.load(Acquire)
}

/// The native look's settings (`crate::mouselook`): `NativeAim` (1, or 0
/// for the right stick only), `AimSensitivity` (radians per mouse count,
/// unset: 0.0015), `InvertY` (0 or 1) and `MenuMouse` (1, or 0 for the
/// pad's way on menus and the map).
#[derive(Clone, Copy, Debug)]
pub(crate) struct AimSettings {
    pub native: bool,
    pub sensitivity: Option<f32>,
    pub invert_y: bool,
    pub menus: bool,
}

impl Default for AimSettings {
    fn default() -> Self {
        Self { native: true, sensitivity: None, invert_y: false, menus: true }
    }
}

/// On-screen button prompt style (`Prompts` in `bindings.ini`, read at startup).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptMode {
    /// Keyboard key caps while `bindings.ini` is active, stock Xbox icons otherwise.
    #[default]
    Auto,
    /// Force PC keyboard & mouse key caps matching `bindings.ini`.
    Keys,
    /// Keep stock Xbox icons.
    Xbox,
    /// PlayStation DualSense / DualShock symbols.
    PlayStation,
}

impl PromptMode {
    pub(crate) const ALL: [Self; 4] = [Self::Auto, Self::Keys, Self::Xbox, Self::PlayStation];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Keys => "keys",
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "keys" | "keycaps" | "keyboard" | "kb" => Self::Keys,
            "xbox" => Self::Xbox,
            "playstation" | "ps" | "dualsense" => Self::PlayStation,
            _ => return None,
        })
    }
}

/// Vehicle controls settings (`crate::vehicle`), from `bindings.ini`:
/// `KeyboardDriving` (default 1) and `VehicleAutoCenter` (`auto` / `off` / `on`, default `auto`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct VehicleSettings {
    pub keyboard_driving: bool,
    pub auto_center: AutoCenterMode,
}

impl Default for VehicleSettings {
    fn default() -> Self {
        Self { keyboard_driving: true, auto_center: AutoCenterMode::Auto }
    }
}

/// Surgical native RAGE action bridge settings (`crate::native_actions`), from `bindings.ini`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeActionSettings {
    pub enabled: bool,
    pub wheel_weapon_switch: bool,
    // Per-poll pilot overrides. The saved wheel setting applies to both directions.
    pub reserve_wheel_up: bool,
    pub reserve_wheel_down: bool,
    pub headlights: u8,
    pub quick_throw: u8,
    pub switch_shoulder: u8,
    pub dive: u8,
    pub vehicle_aim: u8,
}

impl Default for NativeActionSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            wheel_weapon_switch: true,
            reserve_wheel_up: false,
            reserve_wheel_down: false,
            headlights: b'H',
            quick_throw: b'G',
            switch_shoulder: b'X',
            dive: 0x11, // Ctrl
            vehicle_aim: 2, // Mouse2
        }
    }
}

/// Metadata for each live-rebindable control shown in `F10 -> Controls`.
#[derive(Clone, Copy)]
pub(crate) struct ControlMeta {
    pub key: &'static str,
    pub aliases: &'static [&'static str],
    pub label: &'static str,
    pub about: &'static str,
    pub default_text: &'static str,
}

pub(crate) const CONTROLS: &[ControlMeta] = &[
    ControlMeta { key: "MoveUp", aliases: &[], label: "Move / Gas (LS Up)", about: "Move forward on foot, accelerate in vehicles when KeyboardDriving=1.", default_text: "W" },
    ControlMeta { key: "MoveDown", aliases: &[], label: "Back / Brake (LS Down)", about: "Move backward on foot, brake/reverse in vehicles when KeyboardDriving=1.", default_text: "S" },
    ControlMeta { key: "MoveLeft", aliases: &[], label: "Strafe / Steer Left", about: "Left stick left.", default_text: "A" },
    ControlMeta { key: "MoveRight", aliases: &[], label: "Strafe / Steer Right", about: "Left stick right.", default_text: "D" },
    ControlMeta { key: "Sprint", aliases: &[], label: "Auto-Sprint (Optional)", about: "Optional dedicated sprint key while moving (uses SprintMode: tap/holda/click/hold). Default none since A = Shift, Enter.", default_text: "none" },
    ControlMeta { key: "RT", aliases: &[], label: "Shoot / Right Trigger", about: "Hold O for half RT. Add Alt (RightStickMouse) outside paired prompts or in vehicles. Top-row 9/0 lower/raise. Release O to reset. Free keys only.", default_text: "Mouse1" },
    ControlMeta { key: "LT", aliases: &[], label: "Aim / Left Trigger", about: "Hold U for half LT. Add Alt (RightStickMouse) outside paired prompts or in vehicles. Top-row 7/8 lower/raise. Release U to reset. Free keys only.", default_text: "Mouse2" },
    ControlMeta { key: "A", aliases: &[], label: "Sprint / Confirm (A)", about: "Xbox A button: sprint/run, swim faster, confirm in menus (Shift + Enter by default).", default_text: "Shift, Enter" },
    ControlMeta { key: "B", aliases: &[], label: "Reload / Cancel (B)", about: "Xbox B button (reload, cancel/back).", default_text: "R, Backspace" },
    ControlMeta { key: "X", aliases: &[], label: "Jump / Melee (X)", about: "Xbox X button (jump, climb, boat jump, Auto Drive, Camera 1/2/3 on Hold Down, drive-by weapon switch).", default_text: "Space, X" },
    ControlMeta { key: "Y", aliases: &[], label: "Enter / Exit Vehicle (Y)", about: "Xbox Y button.", default_text: "F" },
    ControlMeta { key: "LB", aliases: &[], label: "Weapon Wheel / Loadout (LB)", about: "Xbox Left Bumper.", default_text: "Tab" },
    ControlMeta { key: "RB", aliases: &[], label: "Cover / Car Fire (RB)", about: "Xbox Right Bumper.", default_text: "Q, Mouse5" },
    ControlMeta { key: "LS", aliases: &[], label: "Crouch / Gear (LS)", about: "Crouch on foot. Driving uses Shift/Ctrl to lean. In flight dedicated pitch keys take priority.", default_text: "Ctrl" },
    ControlMeta { key: "RS", aliases: &[], label: "Look Behind (RS)", about: "Xbox Right Stick click.", default_text: "C, Mouse3" },
    ControlMeta { key: "Focus", aliases: &[], label: "Focus / Special (LS+RS)", about: "1-button LS + RS press simultaneously.", default_text: "CapsLock, Mouse4" },
    ControlMeta { key: "Menu", aliases: &[], label: "Pause / Menu (Start)", about: "Open pause menu.", default_text: "Esc" },
    ControlMeta { key: "View", aliases: &[], label: "Camera / Map (View)", about: "Cycle camera distance or open map in aircraft.", default_text: "V" },
    ControlMeta { key: "DpadUp", aliases: &[], label: "D-Pad Up (Phone)", about: "D-Pad Up / Cellphone.", default_text: "Up" },
    ControlMeta { key: "DpadDown", aliases: &[], label: "D-Pad Down", about: "D-Pad Down / Quick Navigation.", default_text: "Down" },
    ControlMeta { key: "DpadLeft", aliases: &[], label: "D-Pad Left", about: "D-Pad Left / Vehicle Menu.", default_text: "Left" },
    ControlMeta { key: "DpadRight", aliases: &[], label: "D-Pad Right / Interact", about: "D-Pad Right / Context Interact / Partner Menu.", default_text: "E, Right" },
    ControlMeta { key: "Horn", aliases: &[], label: "Horn", about: "Sound the horn while driving. Ctrl and Shift are reserved for leaning by default.", default_text: "N" },
    ControlMeta { key: "Handbrake", aliases: &[], label: "Driving Handbrake (A)", about: "Land-vehicle handbrake when KeyboardDriving=1 (boats keep Space=X to jump).", default_text: "Space" },
    ControlMeta { key: "AircraftYawLeft", aliases: &["aircraft_yaw_left", "YawLeft"], label: "Aircraft Yaw Left (X)", about: "Yaw left in aircraft when KeyboardDriving=1 (Space fires RB when Q is yaw).", default_text: "Q" },
    ControlMeta { key: "AircraftYawRight", aliases: &["aircraft_yaw_right", "YawRight"], label: "Aircraft Yaw Right (B)", about: "Yaw right in aircraft when KeyboardDriving=1 (default E; Delete disables).", default_text: "E" },
    ControlMeta { key: "AircraftPitchForward", aliases: &[], label: "Aircraft Pitch Forward", about: "Lower the nose. Bind both pitch directions to use forward/back for throttle.", default_text: "Shift" },
    ControlMeta { key: "AircraftPitchBack", aliases: &[], label: "Aircraft Pitch Back", about: "Raise the nose. Clear either pitch direction to restore forward/back for pitch.", default_text: "Ctrl" },
    ControlMeta { key: "AircraftGear", aliases: &["aircraft_gear", "LandingGear"], label: "Aircraft Landing Gear (LS)", about: "Toggle landing gear while piloting. This key takes priority over Quick Throw.", default_text: "G" },
    ControlMeta { key: "Headlights", aliases: &["headlights"], label: "Vehicle Headlights (Native)", about: "Native PC headlights toggle in cars without ducking (requires NativeActions=1).", default_text: "H" },
    ControlMeta { key: "QuickThrow", aliases: &["quick_throw"], label: "Quick Throw / Detonate", about: "Native PC quick-throw while aiming and detonate explosives (requires NativeActions=1).", default_text: "G" },
    ControlMeta { key: "SwitchShoulder", aliases: &["switch_shoulder"], label: "Switch Shoulder (Aiming)", about: "Native PC camera shoulder swap while aiming on foot without jumping (requires NativeActions=1).", default_text: "X" },
    ControlMeta { key: "Dive", aliases: &["dive"], label: "Swim Dive (Native)", about: "Native PC underwater dive key while swimming (requires NativeActions=1).", default_text: "Ctrl" },
    ControlMeta { key: "VehicleAim", aliases: &["vehicle_aim"], label: "Vehicle Drive-By Aim", about: "Native PC car/boat drive-by aim without braking or opening Weapon Wheel (requires NativeActions=1).", default_text: "Mouse2" },
    ControlMeta { key: "RightStickMouse", aliases: &["right_stick_mouse"], label: "Mouse -> Right Stick", about: "Hold under NativeAim=1 for a steady 360-degree Right Stick with mouse (hotwiring/lockpicking/fishing).", default_text: "Alt" },
    ControlMeta { key: "LookUp", aliases: &[], label: "Right Stick Up (Minigame)", about: "Keyboard Right Stick up fallback. Hold the mouse right-stick modifier (default Alt) for full WASD in vehicles.", default_text: "I" },
    ControlMeta { key: "LookDown", aliases: &[], label: "Right Stick Down (Minigame)", about: "Keyboard Right Stick down fallback (hotwiring/lockpicking).", default_text: "K" },
    ControlMeta { key: "LookLeft", aliases: &[], label: "Right Stick Left (Minigame)", about: "Keyboard Right Stick left fallback (hotwiring/lockpicking).", default_text: "J" },
    ControlMeta { key: "LookRight", aliases: &[], label: "Right Stick Right (Minigame)", about: "Keyboard Right Stick right fallback (hotwiring/lockpicking).", default_text: "L" },
];

// Native look's default when a live edit removes AimSensitivity.
const DEFAULT_AIM_SENSITIVITY: f32 = 0.0015;

const DEFAULT_BINDINGS_INI: &str = "\
# Save to reload bindings while playing, or use F10 -> Controls.
# Restart to change Enabled, NativeAim, MenuMouse or prompt icons.
# Live hotkeys: F5 = on-foot mode, F6 = cursor lock, F8 = auto-center, [/] = AimSensitivity
Sensitivity = 0.135
NativeAim = 1
AimSensitivity = 0.0015
InvertY = 0
MenuMouse = 1
Prompts = auto
# Set to 0 when your on-foot bindings already match the game controller layout.
AutoPadLayout = 1
KeyboardDriving = 1
VehicleAutoCenter = auto
NativeActions = 1
WheelWeaponSwitch = 1
Headlights = H
QuickThrow = G
SwitchShoulder = X
Dive = Ctrl
VehicleAim = Mouse2
Horn = N
Handbrake = Space
AircraftYawLeft = Q
AircraftYawRight = E
AircraftPitchForward = Shift
AircraftPitchBack = Ctrl
AircraftGear = G
Focus = CapsLock, Mouse4
RightStickMouse = Alt
MoveUp = W
MoveDown = S
MoveLeft = A
MoveRight = D
Sprint = none
SprintMode = tap
RT = Mouse1
LT = Mouse2
A = Shift, Enter
B = R, Backspace
X = Space, X
Y = F
LB = Tab
RB = Q, Mouse5
LS = Ctrl
RS = C, Mouse3
Menu = Esc
View = V
DpadUp = Up
DpadDown = Down
DpadLeft = Left
DpadRight = E, Right
LookUp = I
LookDown = K
LookLeft = J
LookRight = L
";

/// The native look's settings; `None` while mouse and keyboard is off.
pub(crate) fn aim_settings() -> Option<AimSettings> {
    load_bindings().map(|b| b.aim)
}

// Set only for a valid Enabled = 0 file. No keyboard polling or live
// bindings store is needed for a controller-only camera preference.
static PAD_CAMERA: OnceLock<AutoCenterMode> = OnceLock::new();

fn pad_vehicle_settings(mode: AutoCenterMode) -> Option<VehicleSettings> {
    // Auto without mouse movement and On both use the stock camera.
    (mode == AutoCenterMode::Off).then_some(VehicleSettings { keyboard_driving: false, auto_center: mode })
}

pub(crate) fn vehicle_settings() -> Option<VehicleSettings> {
    load_bindings().map(|b| b.vehicle).or_else(|| PAD_CAMERA.get().copied().and_then(pad_vehicle_settings))
}

/// Surgical native-action bridge settings; `None` while mouse and keyboard is off.
pub(crate) fn native_action_settings() -> Option<NativeActionSettings> {
    load_bindings().map(|b| b.native_actions)
}

/// The native slots poll independently from the virtual pad. Apply the
/// same pilot overrides there so G cannot toggle gear and QuickThrow together.
pub(crate) fn pilot_native_actions(cfg: NativeActionSettings, held: impl Fn(u8) -> bool) -> NativeActionSettings {
    let Some(b) = load_bindings() else { return cfg };
    let manual = manual_stick_held(&b, user_unlocked(), &held);
    let seat = control_seat(
        Seat::AircraftPilot, crate::vehicle::keyboard_driving(), force_on_foot_mode() || manual,
        crate::native_actions::right_stick_context(|| Seat::AircraftPilot),
    );
    if seat == Seat::AircraftPilot { b.flight.native(cfg) } else { cfg }
}

fn flag(input: &str) -> Option<bool> {
    match input.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn is_unbound(input: &str) -> bool {
    matches!(input.trim().to_ascii_lowercase().as_str(), "" | "none" | "unbound" | "off")
}

struct Bindings {
    enabled: bool,
    buttons: Vec<(u8, u32)>,
    /// Directly reachable digital buttons and triggers, before layout routing.
    bound_pad: u32,
    axes: [Vec<u8>; AXES.len()],
    sensitivity: f32,
    /// Optional auto-sprint keys, independent of the direct A binding.
    sprint: Vec<u8>,
    sprint_mode: SprintMode,
    aim: AimSettings,
    vehicle: VehicleSettings,
    native_actions: NativeActionSettings,
    prompts: PromptMode,
    /// Follow the game's on-foot button layout unless the user mapped it directly.
    auto_pad_layout: bool,
    /// 1-button Focus / Special (`LS + RS` simultaneously; default CapsLock).
    focus: Vec<u8>,
    /// Land-vehicle handbrake key (`Seat::Driver` -> `A`; default Space; yields to `X`
    /// on boats for boat-to-boat jump and in Cinematic Camera for Auto Drive).
    handbrake: u8,
    /// Buttons needing filtered keys when no driving action claims them.
    land_literals: Vec<u8>,
    boat_literals: Vec<u8>,
    horn: u8,
    /// Aircraft yaw left / right keys (`Seat::AircraftPilot` -> `X` / `B`; default Q / E).
    aircraft_yaw_left: u8,
    aircraft_yaw_right: u8,
    aircraft_gear: u8,
    flight: FlightControls,
    /// Modifier held under `NativeAim = 1` to steer the analog Right Stick with the mouse
    /// (carjacking / lockpicking / fishing; default Alt).
    right_stick_mouse: u8,
    /// LT/RT holds and their top-row decrease/increase keys. Zero means unavailable.
    light_triggers: [u8; 2],
    trigger_trim: [[u8; 2]; 2],
}

/// Resolve collisions once per bindings revision. Keep the original lists for
/// F10, including alternates that may become available after another edit.
#[derive(Default)]
struct FlightControls {
    pitch: [Vec<u8>; 2],
    gear: u8,
    consumed: Vec<u8>,
    fire_fallback: u8,
    caps: larp_game::prompts::KeyCapLayout,
}

impl FlightControls {
    fn resolve(b: &Bindings) -> Self {
        let overlaps = |a, b| key_sides(a).iter().any(|side| key_sides(b).contains(side));
        let occupied = |vk| {
            // F5–F10 and the sensitivity brackets run before gameplay sampling
            // or change modes. They cannot supply a reliable flight control.
            if matches!(vk, 0x74..=0x79 | 0xDB | 0xDD) {
                return true;
            }
            [b.aircraft_yaw_left, b.aircraft_yaw_right, b.right_stick_mouse].into_iter()
                .chain(b.axes[..10].iter().flatten().copied())
                .chain(b.focus.iter().copied())
                .any(|other| overlaps(vk, other))
        };
        // Don't take a custom exit, camera or other button for landing gear.
        let mut flight = Self::default();
        if !occupied(b.aircraft_gear)
            && !b.buttons.iter().any(|&(key, bit)| bit != LEFT_STICK && overlaps(key, b.aircraft_gear))
        {
            flight.gear = b.aircraft_gear;
        }
        for (direction, keys) in flight.pitch.iter_mut().enumerate() {
            for &vk in &b.axes[10 + direction] {
                // Stock Shift/A and Ctrl/LS yield only the side used for pitch.
                let conflicts = b.buttons.iter().any(|&(key, bit)| {
                    overlaps(vk, key) && !(bit == A && overlaps(vk, 0x10))
                        && !(bit == LEFT_STICK && overlaps(vk, 0x11) && flight.gear != 0)
                });
                if !conflicts && !occupied(vk) && !overlaps(vk, flight.gear)
                    && !b.axes[11 - direction].iter().any(|&other| overlaps(vk, other))
                {
                    keys.push(vk);
                }
            }
        }
        if flight.pitch.iter().any(Vec::is_empty) {
            // A missing or unusable direction keeps the original stick and triggers.
            flight.pitch = Default::default();
        } else {
            for &vk in b.axes[4..6].iter().chain(&flight.pitch).flatten() {
                flight.consumed.extend(key_sides(vk));
            }
        }
        if flight.gear != 0 {
            flight.consumed.extend(key_sides(flight.gear));
        }
        // Resolve the existing pilot-only Space fallback once, so its
        // prompt and its button use the same decision (#1164, cf. #1084).
        let yaw = [b.aircraft_yaw_left, b.aircraft_yaw_right];
        let yaw_stole_rb = b.buttons.iter().any(|&(vk, bit)| {
            bit == RIGHT_SHOULDER && vk != 0 && yaw.contains(&vk)
        });
        let space_is_only_x = b.buttons.contains(&(0x20, X))
            && !b.buttons.iter().any(|&(vk, bit)| vk == 0x20 && bit != X);
        if yaw_stole_rb && space_is_only_x && !yaw.contains(&0x20) {
            flight.fire_fallback = 0x20;
            // The stock X and RB caps already carry Space and Q. Swap them
            // only when those exact primary keys trade places in flight.
            let first = |bit| b.buttons.iter().find(|&&(_, button)| button == bit).map(|&(vk, _)| vk);
            if first(X) == Some(0x20) && first(RIGHT_SHOULDER) == Some(b.aircraft_yaw_left)
                && flight.remaining(0x20) != 0 && flight.remaining(b.aircraft_yaw_left) != 0
            {
                flight.caps = larp_game::prompts::KeyCapLayout::foot(|source| match source {
                    7 => 11, 11 => 7, other => other,
                });
            }
        }
        flight
    }

    /// Remove only claimed physical keys, e.g. RShift still works for a
    /// generic Shift action when only LShift is used for pitch.
    fn remaining(&self, vk: u8) -> u8 {
        let [l, r] = key_sides(vk);
        match (self.consumed.contains(&l), self.consumed.contains(&r)) {
            (true, true) => 0,
            (true, false) => r,
            (false, true) => l,
            (false, false) => vk,
        }
    }

    fn native(&self, mut cfg: NativeActionSettings) -> NativeActionSettings {
        cfg.quick_throw = self.remaining(cfg.quick_throw);
        cfg.headlights = self.remaining(cfg.headlights);
        cfg.switch_shoulder = self.remaining(cfg.switch_shoulder);
        cfg.dive = self.remaining(cfg.dive);
        cfg.reserve_wheel_up = self.remaining(WHEEL_UP) == 0;
        cfg.reserve_wheel_down = self.remaining(WHEEL_DOWN) == 0;
        cfg
    }
}

fn key(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    if name.len() == 1 && name.as_bytes()[0].is_ascii_alphanumeric() {
        return Some(name.as_bytes()[0]);
    }
    if let Some(hex) = name.strip_prefix("0X") {
        return u8::from_str_radix(hex, 16).ok().filter(|v| *v > 0 && *v < 255);
    }
    Some(match name.as_str() {
        "MOUSE1" | "LMB" | "LEFTMOUSE" => 1,
        "MOUSE2" | "RMB" | "RIGHTMOUSE" => 2,
        "MOUSE3" | "MMB" => 4,
        "MOUSE4" | "XBUTTON1" => 5,
        "MOUSE5" | "XBUTTON2" => 6,
        "WHEELUP" => WHEEL_UP,
        "WHEELDOWN" => WHEEL_DOWN,
        "BACKSPACE" | "BACK" => 8,
        "TAB" => 9,
        "ENTER" | "RETURN" => 13,
        "SHIFT" => 16,
        "LSHIFT" | "LEFT_SHIFT" | "LEFTSHIFT" => 0xA0,
        "RSHIFT" | "RIGHT_SHIFT" | "RIGHTSHIFT" => 0xA1,
        "CTRL" | "CONTROL" => 17,
        "LCTRL" | "LCONTROL" | "LEFT_CTRL" | "LEFTCTRL" => 0xA2,
        "RCTRL" | "RCONTROL" | "RIGHT_CTRL" | "RIGHTCTRL" => 0xA3,
        "ALT" | "MENU" => 18,
        "LALT" | "LMENU" | "LEFT_ALT" | "LEFTALT" => 0xA4,
        "RALT" | "RMENU" | "RIGHT_ALT" | "RIGHTALT" => 0xA5,
        "CAPSLOCK" | "CAPS" => 0x14,
        "ESC" | "ESCAPE" => 27,
        "SPACE" | "SPACEBAR" => 32,
        "PAGEUP" | "PGUP" => 0x21,
        "PAGEDOWN" | "PGDN" => 0x22,
        "END" => 0x23,
        "HOME" => 0x24,
        "LEFT" | "ARROW_LEFT" => 37,
        "UP" | "ARROW_UP" => 38,
        "RIGHT" | "ARROW_RIGHT" => 39,
        "DOWN" | "ARROW_DOWN" => 40,
        "INSERT" | "INS" => 0x2D,
        "DELETE" | "DEL" => 0x2E,
        "NUM0" | "NUMPAD0" => 0x60,
        "NUM1" | "NUMPAD1" => 0x61,
        "NUM2" | "NUMPAD2" => 0x62,
        "NUM3" | "NUMPAD3" => 0x63,
        "NUM4" | "NUMPAD4" => 0x64,
        "NUM5" | "NUMPAD5" => 0x65,
        "NUM6" | "NUMPAD6" => 0x66,
        "NUM7" | "NUMPAD7" => 0x67,
        "NUM8" | "NUMPAD8" => 0x68,
        "NUM9" | "NUMPAD9" => 0x69,
        "F1" => 0x70,
        "F2" => 0x71,
        "F3" => 0x72,
        "F4" => 0x73,
        "F5" => 0x74,
        "F6" => 0x75,
        "F7" => 0x76,
        "F8" => 0x77,
        "F9" => 0x78,
        "F10" => 0x79,
        "F11" => 0x7A,
        "F12" => 0x7B,
        "SEMICOLON" => 0xBA,
        "EQUALS" | "PLUS" => 0xBB,
        "COMMA" => 0xBC,
        "MINUS" => 0xBD,
        "PERIOD" | "DOT" => 0xBE,
        "SLASH" => 0xBF,
        "GRAVE" | "TILDE" => 0xC0,
        "LBRACKET" => 0xDB,
        "BACKSLASH" => 0xDC,
        "RBRACKET" => 0xDD,
        "QUOTE" | "APOSTROPHE" => 0xDE,
        _ => return None,
    })
}

pub(crate) fn vk_name(vk: u8) -> String {
    if vk.is_ascii_uppercase() || vk.is_ascii_digit() {
        return (vk as char).to_string();
    }
    match vk {
        1 => "Mouse1".to_owned(),
        2 => "Mouse2".to_owned(),
        4 => "Mouse3".to_owned(),
        5 => "Mouse4".to_owned(),
        6 => "Mouse5".to_owned(),
        WHEEL_UP => "WheelUp".to_owned(),
        WHEEL_DOWN => "WheelDown".to_owned(),
        8 => "Backspace".to_owned(),
        9 => "Tab".to_owned(),
        13 => "Enter".to_owned(),
        16 => "Shift".to_owned(),
        0xA0 => "LShift".to_owned(),
        0xA1 => "RShift".to_owned(),
        17 => "Ctrl".to_owned(),
        0xA2 => "LCtrl".to_owned(),
        0xA3 => "RCtrl".to_owned(),
        18 => "Alt".to_owned(),
        0xA4 => "LAlt".to_owned(),
        0xA5 => "RAlt".to_owned(),
        0x14 => "CapsLock".to_owned(),
        27 => "Esc".to_owned(),
        32 => "Space".to_owned(),
        0x21 => "PageUp".to_owned(),
        0x22 => "PageDown".to_owned(),
        0x23 => "End".to_owned(),
        0x24 => "Home".to_owned(),
        37 => "Left".to_owned(),
        38 => "Up".to_owned(),
        39 => "Right".to_owned(),
        40 => "Down".to_owned(),
        0x2D => "Insert".to_owned(),
        0x2E => "Delete".to_owned(),
        0x60..=0x69 => format!("Num{}", vk - 0x60),
        0x70..=0x7B => format!("F{}", vk - 0x6F),
        0xBA => "Semicolon".to_owned(),
        0xBB => "Equals".to_owned(),
        0xBC => "Comma".to_owned(),
        0xBD => "Minus".to_owned(),
        0xBE => "Period".to_owned(),
        0xBF => "Slash".to_owned(),
        0xC0 => "Grave".to_owned(),
        0xDB => "LBracket".to_owned(),
        0xDC => "Backslash".to_owned(),
        0xDD => "RBracket".to_owned(),
        0xDE => "Quote".to_owned(),
        _ => format!("0x{vk:02X}"),
    }
}

fn upsert_ini_key(text: &str, key_name: &str, aliases: &[&str], value: &str) -> String {
    let matches_target = |k: &str| {
        k.eq_ignore_ascii_case(key_name) || aliases.iter().any(|a| k.eq_ignore_ascii_case(a))
    };
    let eol = if text.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out_lines: Vec<String> = Vec::new();
    let mut replaced = false;
    for raw_line in text.trim_start_matches('\u{FEFF}').lines() {
        let code = raw_line.split('#').next().unwrap_or("").trim();
        if !code.is_empty()
            && let Some((lhs, _)) = code.split_once('=')
            && matches_target(lhs.trim())
        {
            if !replaced {
                out_lines.push(format!("{key_name} = {value}"));
                replaced = true;
            }
            continue;
        }
        out_lines.push(raw_line.to_owned());
    }
    if !replaced {
        out_lines.push(format!("{key_name} = {value}"));
        // F10 shows both defaults for files predating pitch controls. Keep
        // the other displayed key when writing the first explicit direction.
        if let Some(direction) = AXES[10..].iter().position(|key| key.eq_ignore_ascii_case(key_name)) {
            let counterpart = AXES[11 - direction];
            if !out_lines.iter().any(|line| {
                line.split_once('=').is_some_and(|(lhs, _)| lhs.trim().eq_ignore_ascii_case(counterpart))
            }) && let Some(meta) = CONTROLS.iter().find(|m| m.key == counterpart) {
                out_lines.push(format!("{counterpart} = {}", meta.default_text));
            }
        }
    }
    let mut joined = out_lines.join(eol);
    joined.push_str(eol);
    joined
}

fn save_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ini.new");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}

fn parse(file: &str) -> Result<Bindings, String> {
    parse_bindings(file, false)
}

fn parse_bindings(file: &str, live: bool) -> Result<Bindings, String> {
    let (mut b, has_actions, explicit_layout) = decode_bindings(file)?;
    if has_actions && !explicit_layout {
        // Old custom files may already encode the player's preset. Compare
        // effective keys after legacy defaults, independently of INI order,
        // key aliases and unrelated preferences such as mouse sensitivity.
        static STOCK: OnceLock<Bindings> = OnceLock::new();
        let stock = STOCK.get_or_init(|| decode_bindings(DEFAULT_BINDINGS_INI).expect("stock bindings").0);
        b.auto_pad_layout = b.same_keys(stock);
    }
    if live && !b.enabled {
        return Err("disabling keyboard input requires a restart".to_owned());
    }
    if has_actions || !b.enabled {
        return Ok(b);
    }
    if live {
        return Err("no action assignments yet".to_owned());
    }
    tracing::warn!("bindings.ini has no actions, using default keys for this session");
    decode_bindings(&with_default_keys(file)).map(|(bindings, ..)| bindings)
}

impl Bindings {
    fn same_keys(&self, stock: &Self) -> bool {
        let single = |b: &Self| [
            b.horn, b.handbrake, b.aircraft_yaw_left, b.aircraft_yaw_right, b.aircraft_gear,
            b.right_stick_mouse, b.native_actions.headlights, b.native_actions.quick_throw,
            b.native_actions.switch_shoulder, b.native_actions.dive, b.native_actions.vehicle_aim,
        ];
        fn unique(keys: impl Iterator<Item = u8>) -> impl Iterator<Item = u8> {
            let mut seen = [false; 256];
            keys.filter(move |&vk| !std::mem::replace(&mut seen[usize::from(vk)], true))
        }
        fn buttons(b: &Bindings, bit: u32) -> impl Iterator<Item = u8> + '_ {
            b.buttons.iter().filter_map(move |&(vk, mask)| (bit == mask).then_some(vk))
        }
        single(self) == single(stock)
            && unique(self.focus.iter().copied()).eq(stock.focus.iter().copied())
            && unique(self.sprint.iter().copied()).eq(stock.sprint.iter().copied())
            && self.axes.iter().zip(&stock.axes).all(|(keys, default)| {
                unique(keys.iter().copied()).eq(default.iter().copied())
            })
            && BUTTONS.iter().all(|&(_, bit)| unique(buttons(self, bit)).eq(buttons(stock, bit)))
    }
}

// Only seed a file that declares no actions at all. A partial mapping or an
// explicit unbind is a real layout. Existing preferences take precedence.
fn with_default_keys(file: &str) -> String {
    format!("{DEFAULT_BINDINGS_INI}\n{}", file.trim_start_matches('\u{FEFF}'))
}

// Older launchers could save several keys for an action with only one slot.
// Validate every token so a partial write cannot replace a good live map.
fn primary_key(input: &str) -> Option<u8> {
    if is_unbound(input) {
        return Some(0);
    }
    let mut parts = input.split(',');
    let first = key(parts.next()?)?;
    parts.all(|part| key(part).is_some()).then_some(first)
}

fn decode_bindings(file: &str) -> Result<(Bindings, bool, bool), String> {
    let mut has_actions = false;
    let mut explicit_layout = false;
    let mut b = Bindings {
        enabled: true,
        buttons: Vec::new(),
        bound_pad: 0,
        axes: Default::default(),
        sensitivity: 0.045,
        sprint: Vec::new(),
        sprint_mode: SprintMode::default(),
        aim: AimSettings::default(),
        vehicle: VehicleSettings::default(),
        native_actions: NativeActionSettings::default(),
        prompts: PromptMode::default(),
        auto_pad_layout: true,
        focus: vec![0x14],
        handbrake: 0x20,
        land_literals: Vec::new(),
        boat_literals: Vec::new(),
        horn: b'N',
        aircraft_yaw_left: b'Q',
        aircraft_yaw_right: b'E',
        aircraft_gear: b'G',
        flight: FlightControls::default(),
        right_stick_mouse: 0x12,
        light_triggers: [0; 2],
        trigger_trim: [[0; 2]; 2],
    };
    let mut focus_explicit = false;
    let mut horn_explicit = false;
    let mut pitch_explicit = false;
    for (i, line) in file.trim_start_matches('\u{FEFF}').lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
            continue;
        }
        let err = || format!("line {}: {}", i + 1, line);
        let (out, input) = line.split_once('=').ok_or_else(err)?;
        let out = out.trim();
        if out.eq_ignore_ascii_case("Enabled") {
            b.enabled = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("Sensitivity") {
            b.sensitivity =
                input.trim().parse::<f32>().ok().filter(|s| s.is_finite() && *s > 0.0).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("AimSensitivity") || out.eq_ignore_ascii_case("MouseSensitivity") {
            b.aim.sensitivity = Some(
                input.trim().parse::<f32>().ok().filter(|s| s.is_finite() && *s > 0.0).ok_or_else(err)?,
            );
            continue;
        }
        if out.eq_ignore_ascii_case("NativeAim") {
            b.aim.native = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("MenuMouse") {
            b.aim.menus = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("SprintMode") {
            b.sprint_mode = SprintMode::parse(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("InvertY") {
            b.aim.invert_y = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("Prompts") {
            b.prompts = PromptMode::parse(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("AutoPadLayout") || out.eq_ignore_ascii_case("auto_pad_layout") {
            b.auto_pad_layout = flag(input).ok_or_else(err)?;
            explicit_layout = true;
            continue;
        }
        if out.eq_ignore_ascii_case("KeyboardDriving") || out.eq_ignore_ascii_case("keyboard_driving") {
            b.vehicle.keyboard_driving = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("VehicleAutoCenter") || out.eq_ignore_ascii_case("vehicle_auto_center") {
            b.vehicle.auto_center = AutoCenterMode::parse(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("NativeActions") || out.eq_ignore_ascii_case("native_actions") {
            b.native_actions.enabled = flag(input).ok_or_else(err)?;
            continue;
        }
        if out.eq_ignore_ascii_case("WheelWeaponSwitch") || out.eq_ignore_ascii_case("wheel_weapon_switch") {
            b.native_actions.wheel_weapon_switch = flag(input).ok_or_else(err)?;
            continue;
        }
        let mut single = || {
            has_actions = true;
            let value = primary_key(input).ok_or_else(err)?;
            if input.contains(',') {
                tracing::warn!(action = out, "bindings.ini: using the first key for a single-key action");
            }
            Ok::<u8, String>(value)
        };
        if out.eq_ignore_ascii_case("Headlights") {
            b.native_actions.headlights = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("QuickThrow") || out.eq_ignore_ascii_case("quick_throw") {
            b.native_actions.quick_throw = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("SwitchShoulder") || out.eq_ignore_ascii_case("switch_shoulder") {
            b.native_actions.switch_shoulder = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("Dive") || out.eq_ignore_ascii_case("dive") {
            b.native_actions.dive = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("VehicleAim") || out.eq_ignore_ascii_case("vehicle_aim") {
            b.native_actions.vehicle_aim = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("Focus") {
            has_actions = true;
            if !focus_explicit {
                b.focus.clear();
                focus_explicit = true;
            }
            if !is_unbound(input) {
                let keys = input.split(',').map(|k| key(k).ok_or_else(err)).collect::<Result<Vec<_>, _>>()?;
                b.focus.extend(keys);
            }
            continue;
        }
        if out.eq_ignore_ascii_case("Horn") {
            b.horn = single()?;
            horn_explicit = true;
            continue;
        }
        if out.eq_ignore_ascii_case("Handbrake") {
            b.handbrake = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("AircraftYawLeft")
            || out.eq_ignore_ascii_case("aircraft_yaw_left")
            || out.eq_ignore_ascii_case("YawLeft")
        {
            b.aircraft_yaw_left = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("AircraftYawRight")
            || out.eq_ignore_ascii_case("aircraft_yaw_right")
            || out.eq_ignore_ascii_case("YawRight")
        {
            b.aircraft_yaw_right = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("AircraftGear")
            || out.eq_ignore_ascii_case("aircraft_gear")
            || out.eq_ignore_ascii_case("LandingGear")
        {
            b.aircraft_gear = single()?;
            continue;
        }
        if out.eq_ignore_ascii_case("RightStickMouse") || out.eq_ignore_ascii_case("right_stick_mouse") {
            b.right_stick_mouse = single()?;
            continue;
        }
        let target_is_sprint = out.eq_ignore_ascii_case("Sprint");
        let target_btn = BUTTONS.iter().find(|(name, _)| name.eq_ignore_ascii_case(out)).map(|(_, bit)| *bit);
        let target_axis = AXES.iter().position(|s| s.eq_ignore_ascii_case(out));
        if !target_is_sprint && target_btn.is_none() && target_axis.is_none() {
            tracing::warn!(line = i + 1, key = out, "bindings.ini: ignoring unknown key");
            continue;
        }
        has_actions = true;
        let keys = if is_unbound(input) {
            Vec::new()
        } else {
            input.split(',').map(|k| key(k).ok_or_else(err)).collect::<Result<Vec<_>, _>>()?
        };
        if target_is_sprint {
            b.sprint.extend(keys);
        } else if let Some(bit) = target_btn {
            b.buttons.extend(keys.into_iter().map(|k| (k, bit)));
        } else if let Some(index) = target_axis {
            pitch_explicit |= index >= 10;
            b.axes[index].extend(keys);
        }
    }
    // Legacy files get both defaults. A partial custom pair must not silently
    // claim a second key or make it impossible to pitch in one direction.
    if !pitch_explicit {
        b.axes[10].push(0x10);
        b.axes[11].push(0x11);
    }
    b.bound_pad = b.buttons.iter().fold(0, |mask, &(_, bit)| mask | bit)
        | if b.axes[0].is_empty() { 0 } else { LT }
        | if b.axes[1].is_empty() { 0 } else { RT };
    b.flight = FlightControls::resolve(&b);
    let occupied = |key| {
        b.buttons.iter().any(|&(vk, _)| vk == key)
            || b.axes.iter().any(|axis| axis.contains(&key))
            || b.sprint.contains(&key)
            || b.focus.contains(&key)
            || [
                b.handbrake, b.aircraft_yaw_left, b.aircraft_yaw_right, b.aircraft_gear, b.right_stick_mouse,
                b.native_actions.headlights, b.native_actions.quick_throw, b.native_actions.switch_shoulder,
                b.native_actions.dive, b.native_actions.vehicle_aim,
            ].contains(&key)
    };
    // Older files do not declare Horn. Never take N from another action
    // (especially Y, which exits the vehicle). Honour an explicit choice.
    if !horn_explicit && occupied(b'N') {
        b.horn = 0;
    }
    // Leave explicitly disabled triggers and custom bindings alone.
    let light_key = |axis: usize, key| {
        if b.axes[axis].is_empty() || key == b.horn || occupied(key) { 0 } else { key }
    };
    b.light_triggers = [light_key(0, b'U'), light_key(1, b'O')];
    b.trigger_trim = [
        [light_key(0, b'7'), light_key(0, b'8')],
        [light_key(1, b'9'), light_key(1, b'0')],
    ];
    // Lean and horn consume keys on both seats. Boats keep the land
    // handbrake key (normally Space for X). Only substitute a filtered
    // cap on a boat if the usual first key really is taken there.
    for (bit, source) in [(A, 6), (B, 5), (X, 7)] {
        let first = b.buttons.iter().find(|&&(_, button)| button == bit).map(|&(vk, _)| vk);
        let has_literal = literal_keys(&b, bit).next().is_some();
        let taken_on_both = first.is_some_and(|vk| lean_key(vk) || vk == b.horn);
        if has_literal && taken_on_both {
            b.boat_literals.push(source);
        }
        if bit == A {
            if has_literal && (b.handbrake != 0 || taken_on_both) {
                b.land_literals.push(source);
            }
        } else if b.buttons.iter().any(|&(vk, button)| button == bit && reserved_land_key(&b, vk)) {
            b.land_literals.push(source);
        }
    }
    Ok((b, has_actions, explicit_layout))
}

struct LiveStore {
    path: PathBuf,
    // Serialize writers separately. Polls refreshing their snapshot never wait on file I/O.
    raw_text: Mutex<String>,
    bindings: Mutex<Arc<Bindings>>,
}

/// Resolves an existing `bindings.ini` (env override -> package root -> exe dir ->
/// `%LOCALAPPDATA%\larp`), or picks where to auto-create one when none exists.
fn resolve_bindings_path(
    env_path: Option<PathBuf>,
    exe_dir: Option<&Path>,
    local_app_data: Option<&Path>,
) -> (PathBuf, bool) {
    if let Some(p) = env_path
        && !p.as_os_str().is_empty()
    {
        let exists = p.is_file();
        return (p, exists);
    }
    let in_bin_dir = exe_dir
        .and_then(|d| d.file_name())
        .is_some_and(|n| n.eq_ignore_ascii_case("bin"));
    let parent_root = if in_bin_dir { exe_dir.and_then(|d| d.parent()) } else { None };
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(4);
    if let Some(root) = parent_root {
        candidates.push(root.join("bindings.ini"));
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.join("bindings.ini"));
    }
    if let Some(lad) = local_app_data {
        candidates.push(lad.join("larp").join("bindings.ini"));
    }
    for cand in &candidates {
        if cand.is_file() {
            return (cand.clone(), true);
        }
    }
    // None exist yet: prefer package root if `vodka.exe` lives in `bin\` beside
    // `options.ini` or `series-x.cmd`, else beside `vodka.exe`, else `%LOCALAPPDATA%\larp`.
    if let Some(root) = parent_root
        && (root.join("options.ini").is_file() || root.join("series-x.cmd").is_file())
    {
        return (root.join("bindings.ini"), false);
    }
    if let Some(dir) = exe_dir {
        return (dir.join("bindings.ini"), false);
    }
    if let Some(lad) = local_app_data {
        return (lad.join("larp").join("bindings.ini"), false);
    }
    (PathBuf::from("bindings.ini"), false)
}

fn fallback_base() -> Option<PathBuf> {
    std::env::var_os("LARP_DATA_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(PathBuf::from))
}

fn configured_path() -> (PathBuf, bool) {
    let env_path = std::env::var_os("LARP_MNK_BINDINGS").map(PathBuf::from);
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    resolve_bindings_path(env_path, exe_dir.as_deref(), fallback_base().as_deref())
}

fn controller_prompts(b: &Bindings) -> PromptMode {
    match b.prompts {
        PromptMode::Keys => PromptMode::Auto,
        other => other,
    }
}

fn store() -> Option<&'static LiveStore> {
    static STORE: OnceLock<Option<LiveStore>> = OnceLock::new();
    STORE
        .get_or_init(|| {
            if std::env::var("LARP_MNK")
                .ok()
                .and_then(|v| flag(&v))
                == Some(false)
            {
                tracing::info!("mouse and keyboard: off (LARP_MNK=0)");
                return None;
            }
            let (mut path, exists) = configured_path();
            let raw_text = if exists {
                match std::fs::read_to_string(&path) {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(file = %path.display(), "mouse and keyboard: off, bindings.ini does not read: {e}");
                        return None;
                    }
                }
            } else {
                // Auto-create default bindings.ini so MnK works out of the box even
                // without a pre-copied bindings.ini.
                if let Err(e) = save_atomic(&path, DEFAULT_BINDINGS_INI) {
                    if let Some(base) = fallback_base() {
                        let fallback = base.join("larp").join("bindings.ini");
                        if save_atomic(&fallback, DEFAULT_BINDINGS_INI).is_ok() {
                            path = fallback;
                            tracing::info!(file = %path.display(), "mouse and keyboard: created default bindings.ini");
                        } else {
                            tracing::warn!(file = %path.display(), "mouse and keyboard: could not create bindings.ini ({e}); using built-in defaults in memory");
                        }
                    } else {
                        tracing::warn!(file = %path.display(), "mouse and keyboard: could not create bindings.ini ({e}); using built-in defaults in memory");
                    }
                } else {
                    tracing::info!(file = %path.display(), "mouse and keyboard: created default bindings.ini");
                }
                DEFAULT_BINDINGS_INI.to_owned()
            };
            match parse(&raw_text) {
                Ok(b) if !b.enabled => {
                    let _ = PAD_CAMERA.set(b.vehicle.auto_center);
                    tracing::info!(file = %path.display(), "mouse and keyboard: off (Enabled = 0 in bindings.ini)");
                    None
                }
                Ok(b) => {
                    tracing::info!(
                        file = %path.display(),
                        buttons = b.buttons.len(),
                        sensitivity = b.sensitivity,
                        sprint = ?b.sprint_mode,
                        "mouse and keyboard: on, as bindings.ini binds them"
                    );
                    watch_bindings();
                    Some(LiveStore {
                        path,
                        raw_text: Mutex::new(raw_text),
                        bindings: Mutex::new(Arc::new(b)),
                    })
                }
                Err(e) => {
                    tracing::warn!(file = %path.display(), "mouse and keyboard: off, bindings.ini failed to parse: {e}");
                    None
                }
            }
        })
        .as_ref()
}

/// Thread-local cached bindings snapshot (never locks `store()` on the 8 ms poll
/// unless the file or in-game controls changed).
fn load_bindings() -> Option<Arc<Bindings>> {
    let live = store()?;
    thread_local! {
        static CACHE: std::cell::RefCell<Option<(u64, Arc<Bindings>)>> = const { std::cell::RefCell::new(None) };
    }
    let rev = CONFIG_REV.load(Acquire);
    CACHE.with(|cell| {
        if let Some((cached_rev, ref b)) = *cell.borrow()
            && cached_rev == rev
        {
            return Some(Arc::clone(b));
        }
        let guard = live.bindings.lock().unwrap_or_else(|e| e.into_inner());
        let b = Arc::clone(&guard);
        let cur_rev = CONFIG_REV.load(Acquire);
        drop(guard);
        *cell.borrow_mut() = Some((cur_rev, Arc::clone(&b)));
        Some(b)
    })
}

impl LiveStore {
    // Called with the writer lock held. Release the new revision only after the
    // snapshot and the settings read directly by native hooks are ready.
    fn publish(&self, raw: &mut String, text: String, b: Bindings) {
        *raw = text;
        let mut snapshot = self.bindings.lock().unwrap_or_else(|e| e.into_inner());
        if b.aim.sensitivity != snapshot.aim.sensitivity {
            crate::mouselook::set_sensitivity(b.aim.sensitivity.unwrap_or(DEFAULT_AIM_SENSITIVITY));
        }
        crate::mouselook::set_invert_y(b.aim.invert_y);
        crate::vehicle::set_keyboard_driving(b.vehicle.keyboard_driving);
        crate::vehicle::set_auto_center_mode(b.vehicle.auto_center);
        *snapshot = Arc::new(b);
        CONFIG_REV.fetch_add(1, Release);
    }
}

// A missing file interrupts the sequence. Two equal reads debounce editor saves
// without relying on timestamp granularity or file length.
#[derive(Default)]
struct BindingWatch {
    revision: u64,
    previous: Option<String>,
    pending: bool,
}

impl BindingWatch {
    fn observe(&mut self, revision: u64, text: Option<String>) -> Option<&str> {
        // A quick external undo can match the previous poll even though an
        // in-game save changed the live settings in between.
        if revision != self.revision || text != self.previous {
            self.revision = revision;
            self.pending = text.is_some();
            self.previous = text;
            return None;
        }
        if std::mem::take(&mut self.pending) {
            self.previous.as_deref()
        } else {
            None
        }
    }
}

#[cfg(test)]
const BRACKET_TEST_CHILD: &str = "LARP_TEST_BRACKET_STEPS";

fn watch_bindings() {
    // Keep the isolated bracket test's external edit pending until the keypress.
    #[cfg(test)]
    if std::env::var_os(BRACKET_TEST_CHILD).is_some() {
        return;
    }
    let worker = std::thread::Builder::new().name("bindings-watch".into()).spawn(move || {
        let Some(live) = store() else { return };
        let path = &live.path;
        let mut watch = BindingWatch::default();
        loop {
            std::thread::sleep(Duration::from_millis(300));
            let revision = CONFIG_REV.load(Acquire);
            let Some(text) = watch.observe(revision, std::fs::read_to_string(path).ok()) else {
                continue;
            };
            let mut raw = live.raw_text.lock().unwrap_or_else(|e| e.into_inner());
            // If an in-game save raced this read, the next disk sample wins.
            if CONFIG_REV.load(Acquire) != revision || text == raw.as_str() {
                continue;
            }
            match parse_bindings(text, true) {
                Ok(b) => {
                    live.publish(&mut raw, text.to_owned(), b);
                    tracing::info!(file = %path.display(), "reloaded keyboard and mouse bindings");
                }
                Err(error) => tracing::warn!(%error, "keeping previous keyboard and mouse bindings"),
            }
        }
    });
    if let Err(error) = worker {
        tracing::warn!(%error, "could not watch keyboard and mouse bindings");
    }
}

// Merge F10 edits with the latest external save, even before it has been
// debounced. Never publish a new snapshot if saving failed.
fn save_edit(edit: impl FnOnce(&str) -> Result<String, String>) -> Result<PathBuf, String> {
    let live = store().ok_or("bindings.ini not active")?;
    let mut raw = live.raw_text.lock().unwrap_or_else(|e| e.into_inner());
    let disk = match std::fs::read_to_string(&live.path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => raw.clone(),
        Err(e) => return Err(e.to_string()),
    };
    // Only expand the unchanged settings-only file that was loaded at boot.
    // An external editor may currently be writing a different, incomplete map.
    let text = if disk == *raw && matches!(decode_bindings(&disk), Ok((_, false, _))) {
        edit(&with_default_keys(&disk))?
    } else {
        edit(&disk)?
    };
    let bindings = parse_bindings(&text, true)?;
    save_atomic(&live.path, &text).map_err(|e| e.to_string())?;
    live.publish(&mut raw, text, bindings);
    Ok(live.path.clone())
}

fn mutate_key(key_name: &str, aliases: &[&str], value: &str) -> Result<PathBuf, String> {
    save_edit(|text| {
        parse_bindings(text, true)?;
        Ok(upsert_ini_key(text, key_name, aliases, value))
    })
}

pub fn enabled() -> bool {
    store().is_some()
}

pub fn prompt_mode() -> PromptMode {
    if let Some(b) = load_bindings() {
        return b.prompts;
    }
    // Controller-only play still uses the saved icon preference. Never create a binding file here.
    static PAD_PROMPTS: OnceLock<PromptMode> = OnceLock::new();
    *PAD_PROMPTS.get_or_init(|| {
        let (path, exists) = configured_path();
        if !exists {
            return PromptMode::Auto;
        }
        std::fs::read_to_string(path).ok()
            .and_then(|text| parse(&text).ok())
            .map_or(PromptMode::Auto, |b| controller_prompts(&b))
    })
}

pub(crate) fn set_prompt_mode(mode: PromptMode) -> Result<PathBuf, String> {
    mutate_key("Prompts", &[], mode.as_str())
}

/// Maps `bindings.ini` bindings to `PadControl` (first choice first) for
/// `larp_game::prompts::use_bound_keys`. Right-stick directions are omitted
/// so camera-look prompts keep the stick/mouse picture.
pub fn bound_keys() -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    let Some(b) = load_bindings() else {
        return Vec::new();
    };
    larp_game::prompts::use_driving_keys(driving_keys_of(&b));
    bound_keys_of(&b)
}

fn on_foot_layout(b: &Bindings, layout: PadLayout) -> PadLayout {
    // Even a valid permutation can move a deliberate unbind onto a required
    // button. Preserve literal controls instead of losing that button.
    const PRIMARY: u32 = A | B | X | LEFT_STICK;
    if !b.auto_pad_layout || route_bits(layout, b.bound_pad) & PRIMARY != PRIMARY {
        return PadLayout::default();
    }
    layout
}

// Invert the snapshot selected for this poll, including any held-key deferral.
fn foot_caps(layout: PadLayout) -> larp_game::prompts::KeyCapLayout {
    use larp_game::prompts::KeyCapLayout;
    if layout == PadLayout::default() {
        return KeyCapLayout::default();
    }
    KeyCapLayout::foot(|source| layout.source(source))
}

fn driving_caps(b: &Bindings, seat: Seat, layout: PadLayout) -> larp_game::prompts::KeyCapLayout {
    // Boats free the handbrake binding. If it becomes the first usable fire
    // key, reuse its prebuilt cap at the actual fire destination.
    let boat_fire = seat == Seat::BoatDriver && b.handbrake != 0
        && driving_fire_keys(b, 0).next() == Some(b.handbrake);
    // The inverse considers these only after reserving all action destinations.
    let literal = if seat == Seat::Driver { &b.land_literals } else { &b.boat_literals };
    larp_game::prompts::KeyCapLayout::driving_with_literals(|source| match source {
        6 if boat_fire => Some(layout.source(11)),
        11 if boat_fire => None,
        // Raw stick bindings are not routed through the dedicated Horn action.
        10 if b.horn == 0 => Some(10),
        6 if seat == Seat::BoatDriver || b.handbrake == 0 => None,
        _ => Some(layout.source(source)),
    }, literal)
}

fn lean_key(vk: u8) -> bool {
    matches!(vk, 0x10 | 0x11 | 0xA0..=0xA3)
}

// Mouse RT fires while driving. Keyboard RT accelerates instead, with
// ordinary bumper bindings also available for fire.
fn driving_fire_keys(b: &Bindings, handbrake: u8) -> impl Iterator<Item = u8> + '_ {
    b.axes[1].iter().copied().filter(|&vk| is_mouse_button(vk))
        .chain(b.buttons.iter().filter_map(|&(vk, bit)| (bit == RIGHT_SHOULDER).then_some(vk)))
        .filter(move |&vk| vk != 0 && vk != b.horn && vk != handbrake && !lean_key(vk))
}

fn reserved_land_key(b: &Bindings, vk: u8) -> bool {
    vk == b.handbrake || vk == b.horn || lean_key(vk)
}

fn literal_keys(b: &Bindings, bit: u32) -> impl Iterator<Item = u8> + '_ {
    b.buttons.iter().filter_map(move |&(vk, button)| {
        (button == bit && vk != 0 && !reserved_land_key(b, vk)
            && !matches!(vk, WHEEL_UP | WHEEL_DOWN)).then_some(vk)
    })
}

fn driving_keys_of(b: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    let key = |vk| if vk == 0 { Vec::new() } else { vec![vk] };
    let mut horn = key(b.horn);
    if horn.is_empty() {
        horn.extend(b.buttons.iter().filter_map(|&(vk, button)| {
            (button == LEFT_STICK && !lean_key(vk)).then_some(vk)
        }));
    }
    let mut fire = Vec::new();
    for vk in driving_fire_keys(b, b.handbrake) {
        if !fire.contains(&vk) {
            fire.push(vk);
        }
    }
    let literal = |bit| literal_keys(b, bit).collect();
    vec![
        (C::LeftStick, horn),
        (C::A, key(b.handbrake)),
        (larp_game::prompts::LITERAL_A_SLOT, literal(A)),
        (C::X, literal(X)),
        (C::B, literal(B)),
        (C::LeftTrigger, b.axes[4].clone()),
        (C::RightTrigger, b.axes[5].clone()),
        (C::RightShoulder, fire),
    ]
}

fn bound_keys_of(b: &Bindings) -> Vec<(larp_core::pad::PadControl, Vec<u8>)> {
    use larp_core::pad::PadControl as C;
    let dedup = |iter: Vec<u8>| -> Vec<u8> {
        let mut out = Vec::new();
        for vk in iter {
            if vk != 0 && vk != WHEEL_UP && vk != WHEEL_DOWN && !out.contains(&vk) {
                out.push(vk);
            }
        }
        out
    };
    let btn = |bit: u32| -> Vec<u8> {
        dedup(
            b.buttons
                .iter()
                .filter(|&&(_, bt)| bt == bit)
                .map(|&(vk, _)| vk)
                .collect(),
        )
    };
    let axis = |idx: usize| -> Vec<u8> { dedup(b.axes[idx].clone()) };
    // The same cap names menu Confirm and on-foot A. Only direct A keys
    // work in menus, so keep movement-only sprint keys as label fallbacks.
    let mut a_keys = btn(A);
    if !b.sprint.is_empty() && matches!(b.sprint_mode, SprintMode::TapA | SprintMode::HoldA) {
        a_keys.extend_from_slice(&b.sprint);
        a_keys = dedup(a_keys);
    }
    vec![
        (C::Menu, btn(MENU)),
        (C::View, btn(VIEW)),
        (C::A, a_keys),
        (C::B, btn(B)),
        (C::X, btn(X)),
        (C::Y, btn(Y)),
        (C::Up, btn(UP)),
        (C::Down, btn(DOWN)),
        (C::Left, btn(LEFT)),
        (C::Right, btn(RIGHT)),
        (C::LeftShoulder, btn(LEFT_SHOULDER)),
        (C::RightShoulder, btn(RIGHT_SHOULDER)),
        (C::LeftStick, btn(LEFT_STICK)),
        (C::RightStick, btn(RIGHT_STICK)),
        (C::LeftTrigger, axis(0)),
        (C::RightTrigger, axis(1)),
        (C::LeftStickLeft, axis(2)),
        (C::LeftStickRight, axis(3)),
        (C::LeftStickDown, axis(4)),
        (C::LeftStickUp, axis(5)),
    ]
}

pub(crate) fn bindings_path() -> Option<PathBuf> {
    store().map(|live| live.path.clone())
}

pub(crate) fn aim_sensitivity() -> f32 {
    load_bindings()
        .and_then(|b| b.aim.sensitivity)
        .unwrap_or_else(crate::mouselook::sensitivity)
}

pub(crate) fn set_aim_sensitivity(rad: f32) -> Result<PathBuf, String> {
    let clamped = if rad.is_finite() { rad } else { DEFAULT_AIM_SENSITIVITY }.clamp(0.00005, 0.05);
    mutate_key("AimSensitivity", &["MouseSensitivity"], &clamped.to_string())
}

fn step_aim_sensitivity(factor: f32) -> Result<PathBuf, String> {
    // Read and scale under the same writer lock as F10. Only publish the
    // new sensitivity to the camera after the atomic file write succeeds.
    save_edit(|text| {
        let current = parse_bindings(text, true)?.aim.sensitivity.unwrap_or(DEFAULT_AIM_SENSITIVITY);
        let next = (current.clamp(0.00005, 0.05) * factor).clamp(0.00005, 0.05);
        Ok(upsert_ini_key(text, "AimSensitivity", &["MouseSensitivity"], &next.to_string()))
    })
}

pub(crate) fn stick_sensitivity() -> f32 {
    load_bindings().map_or(0.135, |b| b.sensitivity)
}

pub(crate) fn set_stick_sensitivity(sens: f32) -> Result<PathBuf, String> {
    let clamped = if sens.is_finite() { sens } else { 0.135 }.clamp(0.02, 0.50);
    mutate_key("Sensitivity", &[], &format!("{clamped:.3}"))
}

pub(crate) fn invert_y() -> bool {
    load_bindings().is_some_and(|b| b.aim.invert_y)
}

pub(crate) fn set_invert_y(on: bool) -> Result<PathBuf, String> {
    mutate_key("InvertY", &[], if on { "1" } else { "0" })
}

pub(crate) fn sprint_mode() -> SprintMode {
    load_bindings().map_or_else(SprintMode::default, |b| b.sprint_mode)
}

pub(crate) fn set_sprint_mode(mode: SprintMode) -> Result<PathBuf, String> {
    mutate_key("SprintMode", &[], mode.as_str())
}

pub(crate) fn keyboard_driving_setting() -> bool {
    load_bindings().is_some_and(|b| b.vehicle.keyboard_driving)
}

pub(crate) fn set_keyboard_driving(on: bool) -> Result<PathBuf, String> {
    mutate_key("KeyboardDriving", &["keyboard_driving"], if on { "1" } else { "0" })
}

pub(crate) fn vehicle_auto_center_mode() -> AutoCenterMode {
    load_bindings().map_or_else(|| PAD_CAMERA.get().copied().unwrap_or_default(), |b| b.vehicle.auto_center)
}

pub(crate) fn set_vehicle_auto_center_mode(mode: AutoCenterMode) -> Result<PathBuf, String> {
    mutate_key("VehicleAutoCenter", &["vehicle_auto_center"], mode.as_str())
}

pub(crate) fn native_actions_enabled() -> bool {
    load_bindings().is_some_and(|b| b.native_actions.enabled)
}

pub(crate) fn set_native_actions_enabled(on: bool) -> Result<PathBuf, String> {
    mutate_key("NativeActions", &["native_actions"], if on { "1" } else { "0" })
}

pub(crate) fn wheel_weapon_switch_enabled() -> bool {
    load_bindings().is_some_and(|b| b.native_actions.wheel_weapon_switch)
}

pub(crate) fn set_wheel_weapon_switch_enabled(on: bool) -> Result<PathBuf, String> {
    mutate_key("WheelWeaponSwitch", &["wheel_weapon_switch"], if on { "1" } else { "0" })
}

pub(crate) fn auto_pad_layout_enabled() -> bool {
    load_bindings().is_some_and(|b| b.auto_pad_layout)
}

pub(crate) fn set_auto_pad_layout(on: bool) -> Result<PathBuf, String> {
    mutate_key("AutoPadLayout", &["auto_pad_layout"], if on { "1" } else { "0" })
}

pub(crate) fn format_binding(control_key: &str) -> String {
    let Some(b) = load_bindings() else {
        return "(off)".to_owned();
    };
    let fmt_list = |vks: &[u8]| -> String {
        if vks.is_empty() {
            "(unbound)".to_owned()
        } else {
            vks.iter().copied().map(vk_name).collect::<Vec<_>>().join(", ")
        }
    };
    let fmt_one = |vk: u8| -> String {
        if vk == 0 { "(unbound)".to_owned() } else { vk_name(vk) }
    };
    if control_key.eq_ignore_ascii_case("Sprint") {
        return fmt_list(&b.sprint);
    }
    if control_key.eq_ignore_ascii_case("Focus") {
        return fmt_list(&b.focus);
    }
    if control_key.eq_ignore_ascii_case("Horn") {
        return fmt_one(b.horn);
    }
    if control_key.eq_ignore_ascii_case("Handbrake") {
        return fmt_one(b.handbrake);
    }
    if control_key.eq_ignore_ascii_case("AircraftYawLeft") {
        return fmt_one(b.aircraft_yaw_left);
    }
    if control_key.eq_ignore_ascii_case("AircraftYawRight") {
        return fmt_one(b.aircraft_yaw_right);
    }
    if control_key.eq_ignore_ascii_case("AircraftGear") {
        return fmt_one(b.aircraft_gear);
    }
    if control_key.eq_ignore_ascii_case("Headlights") {
        return fmt_one(b.native_actions.headlights);
    }
    if control_key.eq_ignore_ascii_case("QuickThrow") {
        return fmt_one(b.native_actions.quick_throw);
    }
    if control_key.eq_ignore_ascii_case("SwitchShoulder") {
        return fmt_one(b.native_actions.switch_shoulder);
    }
    if control_key.eq_ignore_ascii_case("Dive") {
        return fmt_one(b.native_actions.dive);
    }
    if control_key.eq_ignore_ascii_case("VehicleAim") {
        return fmt_one(b.native_actions.vehicle_aim);
    }
    if control_key.eq_ignore_ascii_case("RightStickMouse") {
        return fmt_one(b.right_stick_mouse);
    }
    if let Some((_, bit)) = BUTTONS.iter().find(|(n, _)| n.eq_ignore_ascii_case(control_key)) {
        let vks: Vec<u8> = b.buttons.iter().filter(|&&(_, bt)| bt == *bit).map(|&(vk, _)| vk).collect();
        return fmt_list(&vks);
    }
    if let Some(idx) = AXES.iter().position(|n| n.eq_ignore_ascii_case(control_key)) {
        return fmt_list(&b.axes[idx]);
    }
    "(unknown)".to_owned()
}

pub(crate) fn set_binding(control_key: &str, vk: Option<u8>) -> Result<PathBuf, String> {
    let aliases = CONTROLS
        .iter()
        .find(|m| m.key.eq_ignore_ascii_case(control_key))
        .map_or(&[][..], |m| m.aliases);
    let val = vk.map_or_else(|| "none".to_owned(), vk_name);
    mutate_key(control_key, aliases, &val)
}

pub(crate) fn reset_defaults() -> Result<PathBuf, String> {
    save_edit(|_| Ok(DEFAULT_BINDINGS_INI.to_owned()))
}

/// The cursor is hidden: mouse and keyboard on, F10 closed, not unlocked via F6,
/// and the cursor held at the window's centre for the look.
pub(crate) fn hides_cursor() -> bool {
    enabled()
        && !MENU_OPEN.load(Relaxed)
        && !USER_UNLOCKED.load(Relaxed)
        && (crate::mouselook::captured() || mouse().centered)
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum TriggerMode {
    #[default]
    Off,
    Scripted,
    // RightStickMouse already routes vehicle controls as on foot. Keep the
    // actual seat here so changing seats starts a fresh pair of holds.
    Manual(Seat),
}

impl TriggerMode {
    fn select(available: bool, seat: Seat, paired: bool, manual: bool) -> Self {
        if !available {
            Self::Off
        } else if seat == Seat::None && paired {
            Self::Scripted
        } else if manual {
            Self::Manual(seat)
        } else {
            Self::Off
        }
    }

    /// None releases this side. Some(0) holds its exact pressure.
    fn trim(self, b: &Bindings, held: impl Fn(u8) -> bool) -> [Option<i8>; 2] {
        let ctrl_shortcut = held(0x11)
            && !(matches!(b.right_stick_mouse, 0x11 | 0xA2 | 0xA3) && held(b.right_stick_mouse));
        if self == Self::Off || ctrl_shortcut || held(0x09) || held(0x0D) {
            return [None; 2];
        }
        let down = |vk| vk != 0 && held(vk);
        [0, 1].map(|i| {
            down(b.light_triggers[i]).then(|| {
                let [lower, higher] = b.trigger_trim[i];
                i8::from(down(higher)) - i8::from(down(lower))
            })
        })
    }
}

/// Keep both ramps and momentary pressures with the mouse so losing focus
/// or closing capture discards them along with mouse movement.
#[derive(Default)]
struct AnalogTriggers {
    mode: TriggerMode,
    level: [f32; 2],
    pressure: [Option<f32>; 2],
    last: Option<Instant>,
    held_over: [bool; 2],
}

impl AnalogTriggers {
    fn step(&mut self, now: Instant, mode: TriggerMode, held: [bool; 2], trim: [Option<i8>; 2]) {
        if self.mode != mode {
            self.mode = mode;
            self.pressure = [None; 2];
            self.level = [0.0; 2];
            self.last = None;
        }
        if mode != TriggerMode::Scripted {
            // A trigger still down when the drill finishes must be released
            // before it can become a full digital press in the world.
            for (over, down) in self.held_over.iter_mut().zip(held) {
                *over &= down;
            }
            if mode == TriggerMode::Off {
                return;
            }
        } else {
            self.held_over = held;
        }
        let dt = self.last.replace(now).map_or(0.0, |t| now.duration_since(t).as_secs_f32().min(0.1));
        for i in 0..2 {
            // As in larpcity/larp #1579, a complete sweep takes 800 ms.
            // Always start at half, even if a trim key is already down.
            self.pressure[i] = trim[i].map(|dir| match self.pressure[i] {
                None => 0.5,
                Some(p) => (p + f32::from(dir) * dt / 0.8).clamp(0.0, 1.0),
            });
            if self.pressure[i].is_some() {
                // Never build up a hidden mouse squeeze behind a hold.
                self.level[i] = 0.0;
            } else if mode == TriggerMode::Scripted {
                let rate = if held[i] { 0.8 } else { -0.6 };
                self.level[i] = (self.level[i] + rate * dt).clamp(0.0, 1.0);
            }
        }
    }

    fn finish(&self, mut pad: PadState, retain_taps: bool) -> Sample {
        for (i, trigger) in [&mut pad.left_trigger, &mut pad.right_trigger].into_iter().enumerate() {
            if self.mode == TriggerMode::Scripted {
                *trigger = self.pressure[i].unwrap_or(self.level[i]);
            } else if let Some(p) = self.pressure[i] {
                // Explicit clicks still win in manual right-stick mode.
                *trigger = trigger.max(p);
            }
        }
        // Digital retention promotes any trigger above half to a full press.
        Sample { pad, retain_taps: retain_taps && self.mode == TriggerMode::Off }
    }
}

// Defer a rescan as a whole if it would move a continuous press. Mixing
// individual old and new routes can collide and has no unique prompt inverse.
#[derive(Default)]
struct HeldLayout {
    seat: Option<Seat>,
    layout: PadLayout,
    down: [u64; 4],
}

impl HeldLayout {
    fn select(
        &mut self, b: &Bindings, seat: Seat, next: PadLayout, keys: &[KeyState], held: impl Fn(u8) -> bool,
    ) -> PadLayout {
        let mut down = [0u64; 4];
        let index = |vk: u8| (usize::from(vk / 64), 1u64 << (vk % 64));
        for vk in keys.iter().map(|key| key.virtual_key)
            .chain([1, 2, 4, 5, 6, WHEEL_UP, WHEEL_DOWN].into_iter().filter(|&vk| held(vk)))
        {
            let (word, bit) = index(vk);
            down[word] |= bit;
        }
        let previous = std::mem::replace(&mut self.down, down);
        let same_seat = self.seat.replace(seat) == Some(seat);
        if same_seat && self.layout != next {
            let continuous = |vk| key_sides(vk).into_iter().any(|side| {
                let (word, bit) = index(side);
                previous[word] & down[word] & bit != 0
            });
            let moved = |source| self.layout.source(source) != next.source(source);
            let axis = |i: usize, source| moved(source) && b.axes[i].iter().copied().any(continuous);
            let button = b.buttons.iter().any(|&(vk, bit)| {
                (seat == Seat::None || matches!(bit, Y | RIGHT_SHOULDER)) && continuous(vk)
                    && PAD_SOURCES.iter().position(|&mask| mask == bit).is_some_and(|i| moved(i as u8))
            });
            let other = if seat == Seat::None {
                axis(0, 9) || axis(1, 12) || (moved(6) && b.sprint.iter().copied().any(continuous))
            } else {
                axis(4, 9) || axis(5, 12) || axis(0, 9)
                    || (moved(10) && continuous(b.horn))
                    || (seat == Seat::Driver && moved(6) && continuous(b.handbrake))
                    || b.axes[1].iter().any(|&vk| continuous(vk) && moved(if is_mouse_button(vk) { 11 } else { 12 }))
            };
            if button || other {
                return self.layout;
            }
        }
        self.layout = next;
        next
    }
}

#[derive(Default)]
struct Mouse {
    window: usize,
    routing: HeldLayout,
    triggers: AnalogTriggers,
    velocity: [f32; 2],
    stick: [f32; 2],
    /// Positional 360-degree virtual stick for Weapon Wheel (`Tab`), `Alt`
    /// (`RightStickMouse`), and locked-camera minigames (hotwiring/lockpicking):
    /// stays rock-steady at its exact angle when the mouse stops moving.
    pos_stick: [f32; 2],
    /// 0 = inactive, 1 = radial wheel, 2 = Alt right-stick, 3 = locked-camera minigame.
    pos_mode: u8,
    last: Option<Instant>,
    last_motion: Option<Instant>,
    centered: bool,
}

fn mouse() -> MutexGuard<'static, Mouse> {
    static STATE: OnceLock<Mutex<Mouse>> = OnceLock::new();
    STATE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The cursor's displacement from the client area's centre, and the cursor
/// put back there; `None` without the focus, or with the cursor outside
/// the client area before the look has it.
fn recenter(hwnd: HWND, centered: bool) -> Option<[i32; 2]> {
    let mut rect = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    let mut cursor = POINT { x: 0, y: 0 };
    // SAFETY: plain Win32 queries on a window of this process.
    unsafe {
        if wm::GetClientRect(hwnd, &mut rect) == 0 || rect.right <= 0 || rect.bottom <= 0 {
            return None;
        }
        let mut top_left = POINT { x: 0, y: 0 };
        let mut bottom_right = POINT { x: rect.right, y: rect.bottom };
        if windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut top_left) == 0
            || windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut bottom_right) == 0
            || wm::GetCursorPos(&mut cursor) == 0
            || wm::GetForegroundWindow() != hwnd
        {
            return None;
        }
        // Not pulled from the title bar or outside before the look has it.
        if !centered
            && (cursor.x < top_left.x || cursor.x >= bottom_right.x || cursor.y < top_left.y || cursor.y >= bottom_right.y)
        {
            return None;
        }
        let center = POINT {
            x: top_left.x + (bottom_right.x - top_left.x) / 2,
            y: top_left.y + (bottom_right.y - top_left.y) / 2,
        };
        let delta = [cursor.x - center.x, cursor.y - center.y];
        if delta != [0, 0] && wm::SetCursorPos(center.x, center.y) == 0 {
            return None;
        }
        Some(delta)
    }
}

impl Mouse {
    fn sync_window(&mut self, window: usize, buttons: &MouseButtons, taps: &mut Taps) {
        // Focus can leave and return to the same HWND between polls. Reset
        // both analog state and unread presses before sampling any new clicks.
        if buttons.focus_lost.swap(false, Acquire) || self.window != window {
            *self = Self { window, ..Default::default() };
            taps.reset();
        }
    }

    fn update_look(&mut self, delta: [i32; 2], now: Instant, elapsed: Duration, sensitivity: f32) {
        if delta != [0, 0] {
            self.last_motion = Some(now);
            crate::vehicle::note_mouse_motion();
        }
        if self.last_motion.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(40)) {
            self.velocity = [0.0; 2];
            self.stick = [0.0; 2];
            return;
        }
        let seconds = elapsed.as_secs_f32().max(0.001);
        let weight = 1.0 - (-seconds / 0.020).exp();
        // Velocity filtered before it is limited: clamping bursts first
        // loses motion at low frame rates.
        for (v, d) in self.velocity.iter_mut().zip([delta[0] as f32, -(delta[1] as f32)]) {
            let target = d * sensitivity * 0.008 / seconds;
            *v += weight * (target - *v);
        }
        let length = self.velocity[0].hypot(self.velocity[1]);
        if length <= 0.001 {
            self.stick = [0.0; 2];
        } else {
            // Small movements past the controller's dead zone, direction kept.
            let gain = (0.24 + 0.76 * length.min(1.0)) / length;
            self.stick = self.velocity.map(|v| v * gain);
        }
    }

    /// Positional 360-degree virtual thumbstick: integrates mouse counts inside the
    /// unit circle and holds exact angle & deflection steady when the mouse stops.
    fn update_positional_stick(&mut self, delta: [i32; 2], sensitivity: f32) {
        let scale = sensitivity * 0.06;
        let mut x = self.pos_stick[0] + (delta[0] as f32) * scale;
        let mut y = self.pos_stick[1] - (delta[1] as f32) * scale;
        let r = x.hypot(y);
        if r > 1.0 {
            x /= r;
            y /= r;
        }
        self.pos_stick = [x, y];
        self.stick = [x, y];
    }
}

fn normalize_unit_circle(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len > 1.0 { (x / len, y / len) } else { (x, y) }
}

const LT: u32 = 1 << 14;
const RT: u32 = 1 << 15;

// Source order in the title's 0x3000..0x300f controller inputs.
const PAD_SOURCES: [u32; 16] = [
    UP, RIGHT, DOWN, LEFT, Y, B, A, X, LEFT_SHOULDER, LT, LEFT_STICK,
    RIGHT_SHOULDER, RT, RIGHT_STICK, VIEW, MENU,
];

#[derive(Clone, Copy, Default)]
struct GameplayControls {
    layout: PadLayout,
    shoulder_bound: bool,
    blocked_triggers: [bool; 2],
    sprint_tap_release: bool,
}

// Read from the original mask, so swaps and cycles cannot cascade.
fn route_bits(layout: PadLayout, pressed: u32) -> u32 {
    if pressed == 0 || layout == PadLayout::default() {
        return pressed;
    }
    let mut routed = 0;
    for (source, bit) in PAD_SOURCES.into_iter().enumerate() {
        if pressed & bit != 0 {
            routed |= PAD_SOURCES[usize::from(layout.source(source as u8))];
        }
    }
    routed
}

impl GameplayControls {
    fn route(self, buttons: u32, left_trigger: f32, right_trigger: f32) -> (u32, f32, f32) {
        let pressed = buttons
            | if left_trigger > 0.0 { LT } else { 0 }
            | if right_trigger > 0.0 { RT } else { 0 };
        let routed = route_bits(self.layout, pressed);
        (
            routed & !(LT | RT),
            f32::from(u8::from(routed & LT != 0)),
            f32::from(u8::from(routed & RT != 0)),
        )
    }
}

/// Evaluates the virtual gamepad state for the current seat, UI mode, and held keys.
#[allow(clippy::too_many_arguments)]
fn eval_pad(
    b: &Bindings,
    held: impl Fn(u8) -> bool,
    keys: &[KeyState],
    seat: Seat,
    cinematic: bool,
    radial_wheel: bool,
    ui: UiMode,
    ui_pad: PadState,
    sprint_buttons: u32,
    mouse_stick: [f32; 2],
    gameplay_controls: GameplayControls,
) -> PadState {
    let in_world = ui == UiMode::None;
    // Flight axes and gear remain available during Quick Navigation. Only
    // yaw and the Space override yield to the overlay.
    let flying = in_world && seat == Seat::AircraftPilot;
    let other_held = |vk| {
        let key = if flying { b.flight.remaining(vk) } else { vk };
        key != 0 && held(key)
    };
    // Holding D-Pad Down opens the title's Quick Navigation / Camera overlay
    // (`CINEMATIC [Esc]`, `MARKERS [Tab][Q]`, `CAMERA 1/2/3 [Space]`); yield
    // Space handbrake and aircraft yaw/shoot overrides so overlay buttons work
    // natively in cars and aircraft while keeping W/S/A/D driving intact.
    let quick_nav_held = in_world
        && b.buttons
            .iter()
            .any(|&(vk, bit)| bit == DOWN && other_held(vk));
    let driving = in_world && matches!(seat, Seat::Driver | Seat::BoatDriver);
    // The wheel shows literal button caps. Give it Space, Shift and Ctrl
    // while keeping steering, throttle and brake available.
    let driving_buttons = driving && !radial_wheel;
    let driving_shortcuts = driving_buttons && !cinematic && !quick_nav_held;
    let horn_active = driving_shortcuts && b.horn != 0;
    let handbrake_active = driving_shortcuts && seat == Seat::Driver && b.handbrake != 0;
    let piloting = flying && !quick_nav_held;
    let yaw_left_vk = if piloting { b.aircraft_yaw_left } else { 0 };
    let yaw_right_vk = if piloting { b.aircraft_yaw_right } else { 0 };
    let shoot_fallback_vk = if piloting { b.flight.fire_fallback } else { 0 };
    // While aiming on foot with `NativeActions = 1`, suppress the `SwitchShoulder` key
    // (default `X`) from pressing Xbox pad buttons (e.g. `X = Space, X`) so it only fires
    // native `INPUT_SWITCH_SHOULDER` without jumping/rolling/reloading.
    let aiming_on_foot = in_world
        && seat == Seat::None
        && !radial_wheel
        && !quick_nav_held
        && b.axes[0].iter().copied().any(&held);
    let suppress_shoulder_vk = if aiming_on_foot
        && b.native_actions.enabled
        && gameplay_controls.shoulder_bound
    {
        b.native_actions.switch_shoulder
    } else {
        0
    };

    // A direct binding on the auto-sprint key would fill every gap between
    // taps (#874). Keep independent A keys, including the other modifier side.
    let button_held = |vk, bit| {
        if bit == A && gameplay_controls.sprint_tap_release {
            return key_sides(vk).into_iter().any(|side| {
                held(side) && !b.sprint.iter().any(|&key| key_sides(key).contains(&side))
            });
        }
        other_held(vk)
    };
    let mut buttons = b
        .buttons
        .iter()
        .filter(|&&(vk, bit)| {
            !(driving_buttons && lean_key(vk))
                && !(horn_active && vk == b.horn)
                && !(handbrake_active && vk == b.handbrake)
                && !(yaw_left_vk != 0 && vk == yaw_left_vk)
                && !(yaw_right_vk != 0 && vk == yaw_right_vk)
                && !(shoot_fallback_vk != 0 && vk == shoot_fallback_vk)
                && !(suppress_shoulder_vk != 0 && vk == suppress_shoulder_vk)
                && button_held(vk, bit)
        })
        .fold(0, |v, &(_, bit)| v | bit);

    // Only purpose-specific vehicle actions follow the active layout. An
    // additional manual LS (e.g. nitro on Num2) remains a literal pad click.
    let mut vehicle_actions = 0;
    let driving_key = |vk| (horn_active && vk == b.horn) || (handbrake_active && vk == b.handbrake);
    if horn_active && held(b.horn) {
        vehicle_actions |= LEFT_STICK;
    }
    if handbrake_active && held(b.handbrake) {
        vehicle_actions |= A;
    }
    if yaw_left_vk != 0 && other_held(yaw_left_vk) {
        buttons |= X;
    }
    if yaw_right_vk != 0 && other_held(yaw_right_vk) {
        buttons |= B;
    }
    if shoot_fallback_vk != 0 && other_held(shoot_fallback_vk) {
        buttons |= RIGHT_SHOULDER;
    }
    let axis_any = |vks: &[u8], skip_vk: &[u8]| -> f32 {
        u8::from(vks.iter().copied().any(|vk| !skip_vk.contains(&vk) && other_held(vk))) as f32
    };
    let yaw_skip = [yaw_left_vk, yaw_right_vk];
    let trigger = |i: usize| {
        if gameplay_controls.blocked_triggers[i] {
            0.0
        } else {
            axis_any(&b.axes[i], if piloting { &yaw_skip } else { &[] })
        }
    };
    let lt_base = trigger(0);
    let rt_base = trigger(1);
    let move_left = axis_any(&b.axes[2], &[]);
    let move_right = axis_any(&b.axes[3], &[]);
    let axis = |vks: &[u8]| f32::from(u8::from(vks.iter().copied().any(&held)));
    let move_down = axis(&b.axes[4]);
    let move_up = axis(&b.axes[5]);
    let look_left = axis_any(&b.axes[6], &[]);
    let look_right = axis_any(&b.axes[7], &[]);
    let look_down = axis_any(&b.axes[8], &[]);
    let look_up = axis_any(&b.axes[9], &[]);

    // A synthesized A sprint follows the active layout. The optional L3 modes
    // explicitly request a controller stick click and are kept as configured.
    let mut left_trigger = lt_base;
    let mut right_trigger = rt_base;
    if in_world && seat == Seat::None && !radial_wheel && !quick_nav_held {
        (buttons, left_trigger, right_trigger) =
            gameplay_controls.route(buttons | (sprint_buttons & A), lt_base, rt_base);
        buttons |= sprint_buttons & !A;
    } else {
        buttons |= sprint_buttons;
    }
    let mut left_y = move_up - move_down;

    if flying {
        if !b.flight.pitch[0].is_empty() {
            right_trigger = right_trigger.max(move_up);
            left_trigger = left_trigger.max(move_down);
            left_y = axis(&b.flight.pitch[0]) - axis(&b.flight.pitch[1]);
        }
        if b.flight.gear != 0 && held(b.flight.gear) {
            buttons |= LEFT_STICK;
        }
    }

    if driving {
        // W / S are gas / brake, Shift / Ctrl lean (left stick Y).
        // VehicleAim is handled separately from the brake. Cinematic cameras
        // keep the original triggers for the speed prompts.
        if cinematic {
            left_trigger = left_trigger.max(move_down);
            right_trigger = right_trigger.max(move_up);
        } else {
            let aim = b.native_actions.vehicle_aim;
            let vehicle_held = |vk| !driving_key(vk) && held(vk);
            let brake = b.axes[0].iter().copied().any(|vk| {
                !is_mouse_button(vk) && !(b.native_actions.enabled && vk == aim) && vehicle_held(vk)
            });
            let gas = b.axes[1].iter().copied().any(|vk| !is_mouse_button(vk) && vehicle_held(vk));
            let firing = b.axes[1].iter().copied().any(|vk| is_mouse_button(vk) && vehicle_held(vk));
            if !radial_wheel && firing {
                vehicle_actions |= RIGHT_SHOULDER;
            }
            // Keep explicit pad keys in other contexts (radial / quick nav).
            if driving_shortcuts {
                vehicle_actions |= buttons & (Y | RIGHT_SHOULDER);
                buttons &= !(Y | RIGHT_SHOULDER);
            }
            let (mapped, lt, rt) = gameplay_controls.route(
                vehicle_actions,
                f32::from(u8::from(brake)).max(move_down),
                f32::from(u8::from(gas)).max(move_up),
            );
            buttons |= mapped;
            left_trigger = lt;
            right_trigger = rt;
        }
        // A side-specific horn or handbrake consumes just that side. A
        // generic Shift/Ctrl binding consumes both physical keys.
        let lean_held = |generic, left, right| {
            driving_buttons && !driving_key(generic)
                && [left, right].into_iter().any(|vk| !driving_key(vk) && key_held(keys, vk))
        };
        let lean_fwd = u8::from(lean_held(0x10, 0xA0, 0xA1)) as f32;
        let lean_back = u8::from(lean_held(0x11, 0xA2, 0xA3)) as f32;
        let lean = lean_fwd - lean_back;
        // In Cinematic / scripted vehicle cameras, let W/S also drive left_y when
        // Shift/Ctrl are not held so scripted vehicle minigames keep W/S on Left Stick.
        left_y = if cinematic && lean == 0.0 {
            move_up - move_down
        } else {
            lean
        };
    }

    // UI input and explicit physical chords bypass gameplay remapping.
    buttons |= ui_pad.buttons;
    left_trigger = left_trigger.max(ui_pad.left_trigger);
    right_trigger = right_trigger.max(ui_pad.right_trigger);
    if in_world && b.focus.iter().copied().any(other_held) {
        buttons |= LEFT_STICK | RIGHT_STICK;
    }
    let (left_x, left_y) = normalize_unit_circle(move_right - move_left, left_y);
    let (look_x, look_y) = normalize_unit_circle(look_right - look_left, look_up - look_down);
    PadState {
        buttons,
        left_trigger,
        right_trigger,
        left_x,
        left_y,
        // Keyboard look keys override the mouse while held; normalized to unit circle.
        right_x: if look_x != 0.0 || look_y != 0.0 { look_x } else { mouse_stick[0] },
        right_y: if look_x != 0.0 || look_y != 0.0 { look_y } else { mouse_stick[1] },
    }
}

fn positional_mode(wheel: bool, manual: bool, locked: bool, radio: bool) -> u8 {
    if wheel && !radio {
        1
    } else if manual {
        2
    } else if locked && !radio {
        3
    } else {
        0
    }
}

fn manual_stick_held(b: &Bindings, unlocked: bool, held: impl Fn(u8) -> bool) -> bool {
    !unlocked && b.right_stick_mouse != 0 && held(b.right_stick_mouse) && !held(0x0D) && !held(0x09)
}

fn control_seat(actual: Seat, keyboard_driving: bool, force_foot: bool, context: StickContext) -> Seat {
    if keyboard_driving && !force_foot && context != StickContext::Minigame {
        actual
    } else {
        Seat::None
    }
}

pub(super) struct Sample {
    pub pad: PadState,
    pub retain_taps: bool,
}

/// The pad mouse and keyboard make now, `keys` the keyboard's held keys as
/// the poll has them; `None` while off.
pub(super) fn sample(keys: &[KeyState], taps: &mut Taps) -> Option<Sample> {
    let b = load_bindings()?;
    let b = b.as_ref();
    let mut m = mouse();
    // SAFETY: plain Win32 queries.
    let hwnd = unsafe { wm::GetForegroundWindow() };
    let mut pid = 0;
    unsafe { wm::GetWindowThreadProcessId(hwnd, &mut pid) };
    if MENU_OPEN.load(Relaxed) || hwnd.is_null() || pid != std::process::id() {
        crate::mouselook::set_captured(hwnd, false);
        crate::mouselook::set_right_stick_override(false);
        crate::mouselook::set_stick_routed(false);
        if m.window != 0 {
            super::menumouse::cancel();
        }
        *m = Mouse::default();
        *wheel() = Wheel::default();
        crate::native_actions::clear_wheel();
        forget_buttons();
        return Some(Sample { pad: PadState::default(), retain_taps: false });
    }
    m.sync_window(hwnd as usize, &LATCHED, taps);
    // The mouse buttons held now, a bit per virtual key.
    // SAFETY: plain Win32 queries.
    let physical = [1u8, 2, 4, 5, 6]
        .into_iter()
        .filter(|vk| unsafe { GetAsyncKeyState((*vk).into()) } < 0)
        .fold(0u32, |v, vk| v | 1 << vk);
    // On the title's menus and map the mouse is theirs (`menumouse`): its
    // buttons and wheel are not the bindings'. Back in the world, a button
    // still held from a menu's click does nothing until let go.
    let ui = crate::mouselook::ui_mode();
    let was_ui = UI_WAS_ON.swap(ui != UiMode::None, Relaxed);
    if ui != UiMode::None && !was_ui {
        forget_buttons();
        *wheel() = Wheel::default();
        crate::native_actions::clear_wheel();
    } else if ui == UiMode::None && was_ui {
        SWALLOWED.store(physical, Relaxed);
        forget_buttons();
    }
    // A button pressed while the title is held for its pipelines does
    // nothing until let go, so one held as the hold ends presses nothing.
    if larp_gpu::pipeline::holding_input() {
        SWALLOWED.fetch_or(physical, Relaxed);
        forget_buttons();
    }
    // A focus click let go where the window missed its button-up.
    FOCUS_CLICK.fetch_and(physical, Relaxed);
    SWALLOWED.fetch_and(physical, Relaxed);
    let swallowed = ignored_buttons() & physical;
    let mouse_buttons = LATCHED.poll_pad(physical, super::now());
    let ui_pad = super::menumouse::pad(ui, physical);
    let now = Instant::now();
    static START: OnceLock<Instant> = OnceLock::new();
    let ms = now.duration_since(*START.get_or_init(|| now)).as_millis() as u64;
    let wheel_key = wheel().poll(ms);
    let held = |vk: u8| match vk {
        _ if ui != UiMode::None && (is_mouse_button(vk) || vk == WHEEL_UP || vk == WHEEL_DOWN) => false,
        WHEEL_UP | WHEEL_DOWN => wheel_key == Some(vk),
        _ if is_mouse_button(vk) => swallowed & (1 << vk) == 0 && mouse_buttons & (1 << vk) != 0,
        _ => key_held(keys, vk),
    };

    // Hold `RightStickMouse` (default Alt) under `NativeAim = 1` to temporarily
    // pause 1:1 camera look and steer the 360-degree Right Stick with the mouse
    // (carjacking, lockpicking, fishing; ignores Alt+Enter / Alt+Tab).
    let unlocked = USER_UNLOCKED.load(Relaxed);
    let rs_mouse_held = ui == UiMode::None && manual_stick_held(b, unlocked, held);

    // The title's look takes the mouse 1:1 in the world; on its menus (or when
    // unlocked with F6) the cursor is free. On the weapon wheel (`Tab`), while
    // holding `RightStickMouse` (`Alt`), or during a locked-camera minigame
    // (hotwiring / lockpicking / fishing), the mouse drives a positional 360°
    // virtual right stick that holds its exact angle steady when you stop moving.
    let in_world = ui == UiMode::None && crate::mouselook::menu_or_paused().is_none();
    let native_eligible = crate::mouselook::installed() && in_world && !unlocked;
    crate::mouselook::set_captured(hwnd, native_eligible);
    let radial_wheel = crate::mouselook::radial_wheel_active();
    let rs_mouse = native_eligible && rs_mouse_held;
    crate::mouselook::set_right_stick_override(rs_mouse);
    let true_cinematic = crate::vehicle::is_true_cinematic_camera_active();
    let actual_seat = if in_world { crate::vehicle::seat() } else { Seat::None };
    let context = crate::native_actions::right_stick_context(|| actual_seat);
    let aiming = b.axes[0].iter().copied().any(&held);
    let camera_locked = in_world && !unlocked && !radial_wheel
        && (context == StickContext::Minigame
            || (actual_seat == Seat::None && !aiming && !true_cinematic
                && (context == StickContext::Inferred
                    || (context == StickContext::Idle && native_eligible
                        && crate::mouselook::camera_locked_for_minigame()))));
    let pos_mode = positional_mode(
        radial_wheel && (native_eligible || (!crate::mouselook::installed() && !unlocked && ui == UiMode::None)),
        rs_mouse || (!crate::mouselook::installed() && !unlocked && rs_mouse_held),
        camera_locked,
        context == StickContext::Radio,
    );
    let positional_stick = pos_mode != 0;
    crate::mouselook::set_stick_routed(native_eligible && positional_stick);
    let native = native_eligible && !positional_stick;
    let elapsed = m.last.map_or(Duration::from_millis(8), |last| now.duration_since(last));
    if native {
        m.velocity = [0.0; 2];
        m.stick = [0.0; 2];
        m.pos_stick = [0.0; 2];
        m.pos_mode = 0;
        m.centered = false;
        m.last = Some(now);
    } else if positional_stick {
        if m.pos_mode != pos_mode {
            m.pos_stick = [0.0; 2];
            m.stick = [0.0; 2];
            m.pos_mode = pos_mode;
            if crate::mouselook::installed() {
                let _ = crate::mouselook::take_stick_delta();
            }
        }
        let delta = if crate::mouselook::installed() {
            crate::mouselook::take_stick_delta()
        } else if elapsed >= Duration::from_millis(8) {
            let displacement = recenter(hwnd, m.centered);
            let d = if m.centered { displacement.unwrap_or_default() } else { [0, 0] };
            m.centered = displacement.is_some();
            m.last = Some(now);
            d
        } else {
            [0, 0]
        };
        m.update_positional_stick(delta, b.sensitivity);
    } else if unlocked || (crate::mouselook::installed() && !crate::mouselook::captured()) {
        // A menu or F6 unlock: the cursor is the title's and the player's, not the look's.
        *m = Mouse { window: hwnd as usize, routing: std::mem::take(&mut m.routing), ..Default::default() };
    } else if elapsed >= Duration::from_millis(8) {
        m.pos_stick = [0.0; 2];
        m.pos_mode = 0;
        let displacement = recenter(hwnd, m.centered);
        let delta = if m.centered { displacement.unwrap_or_default() } else { [0, 0] };
        m.centered = displacement.is_some();
        m.update_look(delta, now, elapsed, b.sensitivity);
        m.last = Some(now);
    }

    // A stalled camera or an unknown stick mapping cannot establish that
    // driving ended. Only a known minigame or an explicit override takes WASD.
    let any_cinematic = crate::vehicle::is_cinematic_camera_active();
    let minigame_override = rs_mouse_held || context == StickContext::Minigame;
    let seat = control_seat(
        actual_seat, crate::vehicle::keyboard_driving(), force_on_foot_mode() || rs_mouse_held, context,
    );
    let driving = matches!(seat, Seat::Driver | Seat::BoatDriver);
    let cinematic = driving && any_cinematic;
    let (sprint_buttons, sprint_tap_release) =
        lock_sprint().sample(b, held, ui == UiMode::None && !driving && seat != Seat::AircraftPilot, now);

    let quick_nav = b.buttons.iter().any(|&(vk, bit)| bit == DOWN && vk != 0 && held(vk));
    let gameplay = in_world && !radial_wheel && !quick_nav
        && (actual_seat == Seat::None || rs_mouse_held) && crate::vehicle::in_world();
    let foot_gameplay = gameplay && actual_seat == Seat::None;
    let mode = TriggerMode::select(
        gameplay && !unlocked && context != StickContext::Radio && !larp_gpu::pipeline::holding_input(),
        actual_seat,
        foot_gameplay && crate::native_actions::minigame_triggers_active(),
        rs_mouse_held,
    );
    let analog = mode == TriggerMode::Scripted;
    m.triggers.step(now, mode, [aiming, b.axes[1].iter().copied().any(&held)], mode.trim(b, held));
    let on_foot = foot_gameplay && !any_cinematic && !minigame_override && !analog;
    let mut gameplay_controls = GameplayControls::default();
    // Menus, quick navigation, F5 and physical pads retain their own icons.
    let route_driving = in_world && driving && !radial_wheel && !quick_nav && !any_cinematic;
    let selected = if (on_foot && b.auto_pad_layout) || route_driving {
        let detected = crate::native_actions::pad_layout(seat);
        let next = if on_foot { on_foot_layout(b, detected) } else { detected };
        m.routing.select(b, seat, next, keys, held)
    } else {
        m.routing = HeldLayout::default();
        PadLayout::default()
    };
    let caps = if on_foot {
        gameplay_controls.layout = selected;
        gameplay_controls.shoulder_bound = crate::native_actions::shoulder_bound();
        gameplay_controls.sprint_tap_release = sprint_tap_release && !unlocked && !positional_stick;
        foot_caps(selected)
    } else if route_driving {
        gameplay_controls.layout = selected;
        driving_caps(b, seat, gameplay_controls.layout)
    } else if in_world && seat == Seat::AircraftPilot && !quick_nav && !radial_wheel {
        b.flight.caps
    } else {
        larp_game::prompts::KeyCapLayout::default()
    };
    caps.show();
    if gameplay && !analog {
        gameplay_controls.blocked_triggers = m.triggers.held_over;
    }
    let pad = eval_pad(
        b,
        held,
        keys,
        seat,
        cinematic,
        radial_wheel,
        ui,
        ui_pad,
        sprint_buttons,
        m.stick,
        gameplay_controls,
    );
    Some(m.triggers.finish(pad, on_foot && !unlocked))
}


/// The poll reports Shift, Ctrl and Alt by side only (`0xA0`..=`0xA5`).
/// Each generic modifier (`0x10`..=`0x12`) matches either physical key.
fn key_sides(vk: u8) -> [u8; 2] {
    match vk {
        0x10 => [0xA0, 0xA1],
        0x11 => [0xA2, 0xA3],
        0x12 => [0xA4, 0xA5],
        _ => [vk, vk],
    }
}

fn key_held(keys: &[KeyState], vk: u8) -> bool {
    let sides = key_sides(vk);
    keys.iter().any(|k| sides.contains(&k.virtual_key))
}

/// A sprint click starts this long after the player starts moving (the
/// stick already pushed when the game sees it in), and holds this long.
const SPRINT_DELAY: Duration = Duration::from_millis(60);
const SPRINT_CLICK: Duration = Duration::from_millis(120);
/// `tap`: A pressed this long, then let go this long, over and over.
const SPRINT_TAP_ON: Duration = Duration::from_millis(70);
const SPRINT_TAP_OFF: Duration = Duration::from_millis(90);

/// How the optional dedicated `Sprint` key behaves while moving (`SprintMode` in bindings.ini).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SprintMode {
    /// A tapped over and over while moving (GTA Standard layout full sprint).
    #[default]
    TapA,
    /// A held while moving (GTA Standard layout jog / Hold-to-Sprint).
    HoldA,
    /// Left stick clicked once as the player starts moving (Standard FPS preset; crouches on default layout).
    Click,
    /// Left stick held in while moving (Standard FPS preset).
    HoldLs,
}

impl SprintMode {
    pub(crate) const ALL: [Self; 4] = [Self::TapA, Self::HoldA, Self::Click, Self::HoldLs];

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Click => "click",
            Self::HoldLs => "hold",
            Self::TapA => "tap",
            Self::HoldA => "holda",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "click" => Self::Click,
            "hold" | "holdls" => Self::HoldLs,
            "tap" | "tapa" => Self::TapA,
            "holda" => Self::HoldA,
            _ => return None,
        })
    }
}

/// Sprint as the pad does it, while the player moves with a sprint key held
/// (never standing still, where the stick's click is another action).
#[derive(Default)]
struct Sprint {
    /// Since when sprint has been wanted.
    since: Option<Instant>,
}

impl Sprint {
    /// A zero mask can mean either no sprint or the release between two taps.
    fn sample(&mut self, b: &Bindings, held: impl Fn(u8) -> bool, enabled: bool, now: Instant) -> (u32, bool) {
        let wanted = enabled
            && b.sprint.iter().copied().any(&held)
            && b.axes[2..6].iter().any(|vks| vks.iter().copied().any(&held));
        let buttons = self.step(wanted, now, b.sprint_mode);
        (buttons, wanted && b.sprint_mode == SprintMode::TapA && buttons == 0)
    }

    /// The pad buttons sprint presses now.
    fn step(&mut self, wanted: bool, now: Instant, mode: SprintMode) -> u32 {
        if !wanted {
            self.since = None;
            return 0;
        }
        let since = *self.since.get_or_insert(now);
        let t = now.duration_since(since);
        match mode {
            SprintMode::Click => {
                if t >= SPRINT_DELAY && t < SPRINT_DELAY + SPRINT_CLICK {
                    LEFT_STICK
                } else {
                    0
                }
            }
            SprintMode::HoldLs => LEFT_STICK,
            SprintMode::HoldA => A,
            SprintMode::TapA => {
                let period = (SPRINT_TAP_ON + SPRINT_TAP_OFF).as_micros();
                if t.as_micros() % period < SPRINT_TAP_ON.as_micros() { A } else { 0 }
            }
        }
    }
}

fn lock_sprint() -> MutexGuard<'static, Sprint> {
    static SPRINT: OnceLock<Mutex<Sprint>> = OnceLock::new();
    SPRINT.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// The mouse was the menus' at the last poll.
static UI_WAS_ON: AtomicBool = AtomicBool::new(false);
/// Mouse buttons held since a menu let the mouse go: ignored until let go.
static SWALLOWED: AtomicU32 = AtomicU32::new(0);
/// Mask the activating button before focus changes. The poll thread can
/// see it via GetAsyncKeyState before the window receives its button-down.
static ACTIVATING: AtomicU32 = AtomicU32::new(0);
/// The buttons whose press brought the window to the front, a bit per
/// virtual key: ignored until their button-up message.
static FOCUS_CLICK: AtomicU32 = AtomicU32::new(0);

/// The mouse buttons the bindings ignore now, a bit per virtual key.
fn ignored_buttons() -> u32 {
    SWALLOWED.load(Relaxed) | ACTIVATING.load(Acquire) | FOCUS_CLICK.load(Relaxed)
}

/// Whether this message belongs to a click that only brought the window to
/// the front: neither the title's menus (where a click is A) nor the
/// bindings see it, so tabbing back in with the mouse presses nothing. The
/// window still gets the message. Only a click in the client area counts
/// (`WM_MOUSEACTIVATE`'s hit test): one on the frame of a framed window
/// goes to the frame, and the next click inside is a click.
fn focus_click(message: u32, wparam: usize, lparam: isize) -> bool {
    match message {
        wm::WM_MOUSEACTIVATE => {
            let down = ((lparam >> 16) & 0xffff) as u32;
            let mask = if (lparam & 0xffff) as u32 != wm::HTCLIENT {
                0
            } else if down == wm::WM_XBUTTONDOWN {
                // Only the subsequent button message tells us which X button.
                (1 << 5) | (1 << 6)
            } else if let Some((vk, true)) = button_message(down, 0) {
                1 << vk
            } else {
                0
            };
            ACTIVATING.store(mask, Release);
            false
        }
        wm::WM_KILLFOCUS => {
            ACTIVATING.store(0, Relaxed);
            FOCUS_CLICK.store(0, Relaxed);
            false
        }
        _ => match button_message(message, wparam) {
            Some((vk, true)) => {
                let activating = ACTIVATING.load(Relaxed) & (1 << vk) != 0;
                if activating {
                    FOCUS_CLICK.fetch_or(1 << vk, Relaxed);
                }
                ACTIVATING.store(0, Release);
                activating
            }
            Some((vk, false)) => {
                ACTIVATING.fetch_and(!(1 << vk), Relaxed);
                FOCUS_CLICK.fetch_and(!(1 << vk), Relaxed) & (1 << vk) != 0
            }
            _ => false,
        },
    }
}

static PAD_CURSOR_HIDDEN: AtomicBool = AtomicBool::new(false);

fn pad_cursor_hidden(was_hidden: bool, pad: bool, keyboard: bool, free: bool) -> bool {
    !free && !keyboard && (pad || was_hidden)
}

/// Refresh a stationary cursor on its owning window thread when the device changes.
pub(super) fn update_pad_cursor(pad: bool, keyboard: bool) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("LARP_HIDE_PAD_CURSOR").is_ok_and(|s| flag(&s) == Some(true))) {
        return;
    }
    // A held stick must not take the pointer back immediately after mouse movement.
    static PAD_HELD: AtomicBool = AtomicBool::new(false);
    let pressed = !PAD_HELD.swap(pad, Relaxed) && pad;
    let was = PAD_CURSOR_HIDDEN.load(Relaxed);
    let hide = pad_cursor_hidden(was, pressed, keyboard, menu_open() || user_unlocked());
    if hide == was {
        return;
    }
    // SAFETY: only post a cursor refresh to our own foreground client area.
    unsafe {
        let hwnd = wm::GetForegroundWindow();
        let mut pid = 0;
        wm::GetWindowThreadProcessId(hwnd, &mut pid);
        let mut point = POINT::default();
        let mut rect = RECT::default();
        if pid != std::process::id()
            || wm::GetCursorPos(&mut point) == 0
            || wm::WindowFromPoint(point) != hwnd
            || windows_sys::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut point) == 0
            || wm::GetClientRect(hwnd, &mut rect) == 0
            || point.x < 0
            || point.y < 0
            || point.x >= rect.right
            || point.y >= rect.bottom
        {
            PAD_CURSOR_HIDDEN.store(false, Relaxed);
            return;
        }
        PAD_CURSOR_HIDDEN.store(hide, Relaxed);
        if wm::PostMessageW(hwnd, wm::WM_SETCURSOR, hwnd as usize, wm::HTCLIENT as isize) == 0 {
            PAD_CURSOR_HIDDEN.store(false, Relaxed);
        }
    }
}

/// The windows' message handler (`larp_gpu::on_window_input`): mouse
/// buttons and the wheel noted, the buttons forgotten with the focus, and
/// the cursor hidden over the client area while the look holds it. Every
/// message but a hidden cursor's goes on to the window as before.
pub(crate) fn window_message(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize> {
    if message == wm::WM_KILLFOCUS {
        PAD_CURSOR_HIDDEN.store(false, Relaxed);
        super::menumouse::cancel();
    } else if message == wm::WM_SETCURSOR && PAD_CURSOR_HIDDEN.load(Relaxed) {
        // Mouse-generated WM_SETCURSOR has a mouse message in the high word.
        if lparam == wm::HTCLIENT as isize
            && !menu_open()
            && !user_unlocked()
            // SAFETY: plain Win32 query on the window thread.
            && unsafe { wm::GetForegroundWindow() } == hwnd
        {
            // SAFETY: on the window thread, only over our client area.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return Some(1);
        }
        PAD_CURSOR_HIDDEN.store(false, Relaxed);
    }
    if !enabled() {
        return None;
    }
    if focus_click(message, wparam, lparam) {
        return None;
    }
    // Capture Mouse1..Mouse5 clicks while `F10 -> Controls` is listening for a rebind.
    if REBIND_CAPTURING.load(Acquire) && rebind_button(message, wparam, &SWALLOWED, &REBIND_MOUSE_VK) {
        return Some(0);
    }
    crate::mouselook::window_message(hwnd, message, lparam);
    if !MENU_OPEN.load(Relaxed)
        && matches!(
            message,
            wm::WM_LBUTTONDOWN
                | wm::WM_RBUTTONDOWN
                | wm::WM_MBUTTONDOWN
                | wm::WM_XBUTTONDOWN
                | wm::WM_MOUSEWHEEL
        )
    {
        super::note_input(super::LastInput::KeyboardMouse);
    }
    // The title's menus and map: the cursor shows and is theirs.
    let ui = crate::mouselook::ui_mode();
    if ui != UiMode::None {
        match message {
            wm::WM_SETCURSOR if (lparam & 0xFFFF) as u32 == wm::HTCLIENT => {
                // SAFETY: plain Win32 calls on the window's thread; a system cursor.
                unsafe { wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW)) };
                return Some(1);
            }
            wm::WM_KILLFOCUS => LATCHED.lose_focus(),
            _ => {
                super::menumouse::window_message(ui, hwnd, message, wparam, lparam);
            }
        }
        return None;
    }
    match message {
        wm::WM_KEYDOWN => {
            let is_repeat = (lparam & (1 << 30)) != 0;
            if !is_repeat && !MENU_OPEN.load(Relaxed) {
                match wparam {
                    0x74 /* VK_F5 */ => {
                        let next = !FORCE_ON_FOOT_MODE.fetch_xor(true, std::sync::atomic::Ordering::SeqCst);
                        tracing::info!(active = next, "mouse and keyboard: force on-foot mode toggled (F5)");
                    }
                    0x75 /* VK_F6 */ => {
                        let unlocked = !USER_UNLOCKED.fetch_xor(true, std::sync::atomic::Ordering::SeqCst);
                        if unlocked {
                            crate::mouselook::set_captured(hwnd, false);
                            // Show the arrow immediately without waiting for the next WM_SETCURSOR.
                            // SAFETY: plain Win32 call on the window's thread; a system cursor.
                            unsafe { wm::SetCursor(wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW)) };
                        }
                        tracing::info!(unlocked, "mouse and keyboard: cursor lock toggled (F6)");
                    }
                    0x77 /* VK_F8 */ if crate::vehicle::auto_center_hook_active() => {
                        let next = crate::vehicle::cycle_auto_center();
                        let _ = set_vehicle_auto_center_mode(next);
                    }
                    0xDB | 0xDD if crate::mouselook::captured() => {
                        let factor = if wparam == 0xDB { 1.0 / 1.15 } else { 1.15 };
                        match step_aim_sensitivity(factor) {
                            Ok(_) => tracing::info!(aim_sensitivity = aim_sensitivity(), "mouse and keyboard: AimSensitivity adjusted"),
                            Err(error) => tracing::warn!(%error, "mouse and keyboard: could not save AimSensitivity"),
                        }
                    }
                    _ => {}
                }
            }
        }
        wm::WM_MOUSEWHEEL if !larp_gpu::pipeline::holding_input() => {
            wheel_scroll(hwnd, i32::from((wparam >> 16) as u16 as i16));
        }
        wm::WM_KILLFOCUS => {
            LATCHED.lose_focus();
            crate::mouselook::clear_motion();
            crate::native_actions::clear_wheel();
        }
        wm::WM_SETCURSOR if (lparam & 0xFFFF) as u32 == wm::HTCLIENT && hides_cursor() => {
            // SAFETY: a plain Win32 call on the window's thread.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            return Some(1);
        }
        _ => {
            note_button(message, wparam);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_single_key_lists_keep_the_rest_of_the_map_active() {
        let file = "Headlights = H, J\nHandbrake = Space, Tab\nA = Enter, Shift\nMoveUp = W\nFocus = Z, X";
        for live in [false, true] {
            let b = parse_bindings(file, live).unwrap();
            assert_eq!(b.native_actions.headlights, b'H');
            assert_eq!(b.handbrake, 0x20);
            assert_eq!(b.focus, [b'Z', b'X']);
            assert_eq!(b.buttons.len(), 2);
            assert_eq!(b.axes[5], [b'W']);
            assert!(parse_bindings("Headlights = H, ", live).is_err());
            assert!(parse_bindings("Headlights = H, invalid", live).is_err());
        }
        assert_eq!(parse("Handbrake = none").unwrap().handbrake, 0);
    }

    #[test]
    fn settings_only_recovers_at_startup_but_never_replaces_a_live_map() {
        for file in ["", "# comment", "OtherMod = 1", "\u{feff}NativeAim = 0"] {
            let b = parse(file).unwrap();
            assert_eq!(b.axes[5], [b'W']);
            assert!(b.buttons.iter().any(|&(k, _)| k == 13));
            assert!(parse_bindings(file, true).is_err());
        }
        assert!(!parse("NativeAim = 0").unwrap().aim.native);
        assert!(!parse("Enabled = 0").unwrap().enabled);
        for file in ["A = none", "Focus = off", "Headlights = H"] {
            assert!(parse(file).unwrap().buttons.is_empty());
        }
    }

    #[test]
    fn controller_only_camera_does_not_enable_keyboard_driving() {
        let b = parse("Enabled = 0\nKeyboardDriving = 1\nVehicleAutoCenter = off").unwrap();
        assert!(!b.enabled);
        let cfg = pad_vehicle_settings(b.vehicle.auto_center).unwrap();
        assert!(!cfg.keyboard_driving);
        assert_eq!(cfg.auto_center, AutoCenterMode::Off);
        for text in ["Enabled = 0", "Enabled = 0\nVehicleAutoCenter = on"] {
            assert!(pad_vehicle_settings(parse(text).unwrap().vehicle.auto_center).is_none());
        }
    }

    #[test]
    fn auto_pad_layout_is_a_live_setting_not_an_action_binding() {
        assert!(parse(DEFAULT_BINDINGS_INI).unwrap().auto_pad_layout);
        let b = parse("auto_pad_layout = off").unwrap();
        assert!(!b.auto_pad_layout);
        assert_eq!(b.axes[5], [b'W']);
        assert!(parse_bindings("AutoPadLayout = 0", true).is_err());
        assert!(parse_bindings("A = Space\nAutoPadLayout = maybe", true).is_err());
        let text = "A = Space\nAutoPadLayout = 0\nAUTO_PAD_LAYOUT = Yes # restore";
        assert!(parse_bindings(text, true).unwrap().auto_pad_layout);
    }

    #[test]
    fn legacy_auto_layout_compares_keys_after_backfill_and_respects_explicit_choices() {
        let legacy = DEFAULT_BINDINGS_INI.lines()
            .filter(|line| !["AutoPadLayout", "Horn", "AircraftPitch", "AircraftGear"]
                .iter().any(|name| line.starts_with(name)))
            .collect::<Vec<_>>().join("\n");
        let stock = legacy.replace("Shift, Enter", "0x10, Return").replace("Ctrl", "Control")
            .replace("MoveUp = W", "MoveUp = 0x57").replace("0.135", "0.2");
        assert!(parse(&stock).unwrap().auto_pad_layout);
        assert!(!parse(&format!("{stock}\nAutoPadLayout = 0")).unwrap().auto_pad_layout);
        for custom in [
            legacy.replace("B = R, Backspace", "B = C, Backspace"),
            legacy.replace("LS = Ctrl", "LS = none"),
            legacy.replace("MoveUp = W", "MoveUp = Z"),
            legacy.replace("SwitchShoulder = X", "SwitchShoulder = Z"),
            "A = Space\nB = Ctrl\nLS = Shift\nX = R".to_owned(),
        ] {
            assert!(!parse(&custom).unwrap().auto_pad_layout, "{custom}");
            assert!(!parse(&format!("{custom}\nAutoPadLayout = 0")).unwrap().auto_pad_layout);
            assert!(parse(&format!("{custom}\nauto_pad_layout = 1")).unwrap().auto_pad_layout);
        }
    }

    #[test]
    fn only_stable_valid_external_edits_can_replace_bindings() {
        let mut watch = BindingWatch::default();
        let original = "MoveUp = W\n";
        let edited = "MoveUp = Z\n";
        assert_eq!(watch.observe(1, Some(original.into())), None);
        assert_eq!(watch.observe(1, Some(edited.into())), None);
        assert_eq!(watch.observe(1, None), None);
        assert_eq!(watch.observe(1, Some(edited.into())), None);
        assert_eq!(watch.observe(1, Some(edited.into())), Some(edited));
        assert_eq!(watch.observe(1, Some(edited.into())), None);
        assert_eq!(watch.observe(2, Some(edited.into())), None);
        assert_eq!(watch.observe(2, Some(edited.into())), Some(edited));
        for invalid in ["", "# saving", "Unknown = X", "MoveUp = bogus", "AimSensitivity = NaN", "Enabled = 0"] {
            assert!(parse_bindings(invalid, true).is_err(), "{invalid}");
        }
        let recovered = parse_bindings("Unknown = X\nMoveUp = Z\nAimSensitivity = 0.0012\n", true).unwrap();
        assert_eq!(recovered.axes[5], vec![b'Z']);
        assert_eq!(recovered.aim.sensitivity, Some(0.0012));
    }

    // Run in a child so the process-wide store and watcher use a private file.
    #[test]
    fn watch_external_saves() {
        if std::env::var_os("VODKA_TEST_BINDINGS_CHILD").is_none() {
            let path = std::env::temp_dir().join(format!("vodka-bindings-{}.ini", std::process::id()));
            save_atomic(&path, "MoveUp = W\n").unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "modules::gameinput::mnk::tests::watch_external_saves"])
                .env("VODKA_TEST_BINDINGS_CHILD", &path)
                .env("LARP_MNK", "1")
                .env("LARP_MNK_BINDINGS", &path)
                .status()
                .unwrap();
            std::fs::remove_file(path).unwrap();
            assert!(status.success());
            return;
        }
        let path = PathBuf::from(std::env::var_os("VODKA_TEST_BINDINGS_CHILD").unwrap());
        assert_eq!(path, PathBuf::from(std::env::var_os("LARP_MNK_BINDINGS").unwrap()));
        assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
        let forward = || load_bindings().unwrap().axes[5].clone();
        assert_eq!(forward(), vec![b'W']);
        std::fs::write(&path, "MoveUp = bogus\n").unwrap();
        std::thread::sleep(Duration::from_millis(800));
        assert_eq!(forward(), vec![b'W']);
        let initial = crate::mouselook::sensitivity();
        assert!(set_aim_sensitivity(0.0014).is_err());
        assert_eq!(crate::mouselook::sensitivity(), initial);
        save_atomic(&path, "MoveUp = Z\nAimSensitivity = 0.0012\nAutoPadLayout = 0\n").unwrap();
        let start = Instant::now();
        while forward() != vec![b'Z'] {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(aim_sensitivity(), 0.0012);
        assert_eq!(crate::mouselook::sensitivity(), 0.0012);
        // A live F10 rebind must preserve the layout choice on disk and in the poll cache.
        assert!(!auto_pad_layout_enabled());
        set_binding("A", Some(0x20)).unwrap();
        assert!(!auto_pad_layout_enabled());
        assert!(std::fs::read_to_string(&path).unwrap().contains("AutoPadLayout = 0"));
        // Merge the latest external edit and collapse aliases into a single assignment.
        save_atomic(&path, "MoveUp = S\nauto_pad_layout = 0\nAutoPadLayout = off\n").unwrap();
        set_auto_pad_layout(true).unwrap();
        assert!(auto_pad_layout_enabled());
        assert_eq!(forward(), vec![b'S']);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "MoveUp = S\nAutoPadLayout = 1\n");
        set_auto_pad_layout(false).unwrap();
        assert!(!auto_pad_layout_enabled());
        std::fs::write(&path, "MoveUp = S\n").unwrap();
        set_aim_sensitivity(0.0014).unwrap();
        assert_eq!(forward(), vec![b'S']);
        assert!(!auto_pad_layout_enabled(), "legacy custom keys stay literal after a sensitivity edit");
        let saved = std::fs::read_to_string(&path).unwrap();
        assert!(saved.contains("MoveUp = S"));
        assert!(!saved.contains("AutoPadLayout"));
        // Block the atomic save and check that neither the live hook nor the
        // thread-local cache sees the failed edit.
        let temp = path.with_extension("ini.new");
        std::fs::create_dir(&temp).unwrap();
        assert!(set_auto_pad_layout(true).is_err());
        assert!(!auto_pad_layout_enabled());
        let result = set_aim_sensitivity(0.002);
        let step = step_aim_sensitivity(1.15);
        std::fs::remove_dir(temp).unwrap();
        assert!(result.is_err());
        assert!(step.is_err());
        assert_eq!(aim_sensitivity(), 0.0014);
        assert_eq!(crate::mouselook::sensitivity(), 0.0014);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), saved);
    }

    fn ks(vk: u8) -> KeyState {
        KeyState { virtual_key: vk, ..Default::default() }
    }

    #[test]
    fn bracket_steps_round_trip_at_low_sensitivity() {
        // The live store and sensitivity are process-wide. Use a fresh store
        // and a private bindings.ini for the actual hotkey/save/reload path.
        if std::env::var_os(BRACKET_TEST_CHILD).is_some() {
            let ini = PathBuf::from(std::env::var_os("LARP_MNK_BINDINGS").unwrap());
            assert!(ini.starts_with(std::env::temp_dir()));
            assert_eq!(bindings_path(), Some(ini.clone()));
            let check = |expected: f32| {
                assert_eq!(aim_sensitivity(), expected);
                assert_eq!(crate::mouselook::sensitivity(), expected);
                let text = std::fs::read_to_string(&ini).unwrap();
                assert_eq!(parse(&text).unwrap().aim.sensitivity, Some(expected));
                assert!(text.contains("MoveUp = S"));
                assert_eq!(load_bindings().unwrap().axes[5], [b'S']);
            };
            set_aim_sensitivity(0.0014).unwrap();
            // The editor saved a new value and a binding before the watcher ran.
            save_atomic(&ini, "MoveUp = S\nMouseSensitivity = 0.0001\n").unwrap();
            assert_eq!(aim_sensitivity(), 0.0014);
            let mut expected = 0.0001f32;
            for factor in [1.15, 1.0 / 1.15] {
                expected *= factor;
                assert_eq!(step_aim_sensitivity(factor).unwrap(), ini);
                check(expected);
            }
            for (limit, factor) in [(0.00005, 1.0 / 1.15), (0.05, 1.15)] {
                set_aim_sensitivity(limit).unwrap();
                step_aim_sensitivity(factor).unwrap();
                check(limit);
            }

            // An editor removed the setting before the watcher ran. Use the
            // same default as the live reload, not the previous camera value.
            save_atomic(&ini, "MoveUp = S\n").unwrap();
            step_aim_sensitivity(1.15).unwrap();
            check(DEFAULT_AIM_SENSITIVITY * 1.15);

            // An incomplete save must not be repaired by replacing the bad key.
            set_aim_sensitivity(0.0014).unwrap();
            let revision = CONFIG_REV.load(Acquire);
            for invalid in ["MoveUp = Z\nAimSensitivity = NaN\n", "AimSensitivity = 0.002\n"] {
                save_atomic(&ini, invalid).unwrap();
                assert!(step_aim_sensitivity(1.15).is_err());
                assert_eq!(std::fs::read_to_string(&ini).unwrap(), invalid);
                assert_eq!(CONFIG_REV.load(Acquire), revision);
                assert_eq!(aim_sensitivity(), 0.0014);
                assert_eq!(crate::mouselook::sensitivity(), 0.0014);
            }
            return;
        }

        let dir = std::env::temp_dir().join(format!("vodka-brackets-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env("LARP_MNK", "1")
            .env("LARP_MNK_BINDINGS", dir.join("bindings.ini"))
            .env(BRACKET_TEST_CHILD, "1")
            .output()
            .unwrap();
        std::fs::remove_file(dir.join("bindings.ini")).unwrap();
        std::fs::remove_dir(dir).unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn stock_bindings() -> Bindings {
        parse(
            "NativeAim = 1\n\
             MoveUp = W\nMoveDown = S\nMoveLeft = A\nMoveRight = D\n\
             Sprint = none\nSprintMode = tap\n\
             RT = Mouse1\nLT = Mouse2\n\
             A = Shift, Enter\nB = R, Backspace\nX = Space, X\nY = F\n\
             LB = Tab\nRB = Q\nLS = Ctrl\nRS = C, Mouse3\n\
             DpadDown = Down\nDpadRight = E, Right\n\
             Focus = CapsLock, Mouse4\n",
        )
        .expect("stock bindings parse")
    }

    #[test]
    fn radio_skips_automatic_stick_routes_but_keeps_manual_control() {
        for wheel in [false, true] {
            assert_eq!(positional_mode(wheel, false, true, true), 0);
            assert_eq!(positional_mode(wheel, true, false, true), 2);
        }
        assert_eq!(positional_mode(true, false, false, false), 1);
        assert_eq!(positional_mode(false, false, true, false), 3);
    }

    #[test]
    fn scripted_triggers_ramp_independently_and_limit_hitches() {
        let mut analog = AnalogTriggers::default();
        let at = Instant::now();
        let mut step = |ms, held| {
            analog.step(at + Duration::from_millis(ms), TriggerMode::Scripted, held, [None; 2]);
            analog.level
        };
        assert_eq!(step(0, [true, true]), [0.0; 2]);
        let [lt, rt] = step(100, [true, true]);
        assert!((lt - 0.08).abs() < 1e-6 && lt == rt);
        let [lt, rt] = step(1100, [true, false]);
        assert!((lt - 0.16).abs() < 1e-6 && (rt - 0.02).abs() < 1e-6);
        for n in 12..25 {
            step(n * 100, [true, false]);
        }
        assert_eq!(step(2500, [true, false]), [1.0, 0.0]);
    }

    fn trigger_sample(
        mouse: &mut Mouse,
        b: &Bindings,
        now: Instant,
        scripted: bool,
        vks: &[u8],
    ) -> [f32; 2] {
        let pad = pressure_sample(mouse, b, now, Seat::None, scripted, true, vks).pad;
        [pad.left_trigger, pad.right_trigger]
    }

    fn pressure_sample(
        mouse: &mut Mouse,
        b: &Bindings,
        now: Instant,
        actual_seat: Seat,
        paired: bool,
        available: bool,
        vks: &[u8],
    ) -> Sample {
        let keys: Vec<_> = vks.iter().copied().map(ks).collect();
        let held = |vk| key_held(&keys, vk);
        let manual = manual_stick_held(b, false, held);
        let seat = control_seat(actual_seat, true, manual, StickContext::Idle);
        let mode = TriggerMode::select(available, actual_seat, paired, manual);
        let down = [0, 1].map(|i| b.axes[i].iter().copied().any(&held));
        mouse.triggers.step(now, mode, down, mode.trim(b, held));
        let mut controls = GameplayControls::default();
        if mode != TriggerMode::Scripted {
            controls.blocked_triggers = mouse.triggers.held_over;
        }
        let pad = eval_pad(
            b, held, &keys, seat, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], controls,
        );
        // Exercise the final retention guard even if the caller would enable it.
        mouse.triggers.finish(pad, true)
    }

    #[test]
    fn light_triggers_hold_independently_and_never_charge_behind_the_keys() {
        let mut mouse = Mouse::default();
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let at = Instant::now();
        let mut press = |ms, vks: &[u8]| {
            trigger_sample(&mut mouse, &b, at + Duration::from_millis(ms), true, vks)
        };
        assert_eq!(press(0, b"U"), [0.5, 0.0]);
        assert_eq!(press(8, b"UO"), [0.5; 2]);
        assert_eq!(press(60000, b"UO"), [0.5; 2]);
        assert_eq!(press(60008, b"O"), [0.0, 0.5]);
        assert_eq!(press(60016, &[]), [0.0; 2]);
        for n in 1..=20 {
            let [lt, rt] = press(60016 + n * 100, &[b'U', 2, 1]);
            assert_eq!(lt, 0.5);
            assert!((rt - (n as f32 * 0.08).min(1.0)).abs() < 1e-6);
        }
        assert_eq!(press(62116, &[1]), [0.0, 1.0]);
        assert_eq!(press(62216, b"O"), [0.0, 0.5]);
        assert_eq!(press(62316, &[]), [0.0; 2]);
    }

    #[test]
    fn trigger_trim_sustains_clamps_and_restarts_each_hold_at_half() {
        let mut mouse = Mouse::default();
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let at = Instant::now();
        let mut press = |ms, vks: &[u8]| {
            trigger_sample(&mut mouse, &b, at + Duration::from_millis(ms), true, vks)
        };
        assert_eq!(press(0, b"7890"), [0.0; 2]);
        assert_eq!(press(100, b"UO80"), [0.5; 2]);
        assert_eq!(press(200, b"UO89"), [0.625, 0.375]);
        assert_eq!(press(300, b"UO7890"), [0.625, 0.375]);
        assert_eq!(press(400, b"UO"), [0.625, 0.375]);
        assert_eq!(press(60000, b"UO89"), [0.75, 0.25]);
        assert_eq!(press(60100, b"O89"), [0.0, 0.125]);
        assert_eq!(press(60200, b"UO79"), [0.5, 0.0]);
        assert_eq!(press(60300, b"UO79"), [0.375, 0.0]);
        assert_eq!(press(60400, b"U70"), [0.25, 0.0]);
        assert_eq!(press(60500, b"UO70"), [0.125, 0.5]);
        for n in 1..=5 {
            assert_eq!(press(60500 + n * 100, b"UO70"), [0.0, (0.5 + n as f32 * 0.125).min(1.0)]);
        }
        assert_eq!(press(61100, b"UO"), [0.0, 1.0]);
        assert_eq!(press(61200, b"UO89"), [0.125, 0.875]);
        assert_eq!(press(61300, b"89"), [0.0; 2]);
    }

    #[test]
    fn manual_rpm_is_explicit_and_yields_to_clicks_after_driving() {
        let b = stock_bindings();
        for seat in [Seat::Driver, Seat::BoatDriver, Seat::AircraftPilot, Seat::Passenger] {
            let mut mouse = Mouse::default();
            let at = Instant::now();
            let mut press = |ms, vks: &[u8]| {
                // Even a stale pair signal must not automate a vehicle seat.
                let sample = pressure_sample(&mut mouse, &b, at + Duration::from_millis(ms), seat, true, true, vks);
                [sample.pad.left_trigger, sample.pad.right_trigger]
            };
            assert_eq!(press(0, b"UO80"), [0.0; 2]);
            if matches!(seat, Seat::Driver | Seat::BoatDriver) {
                assert_eq!(press(10, b"WUO"), [0.0, 1.0]);
                assert_eq!(press(20, b"SUO"), [1.0, 0.0]);
            }
            assert_eq!(press(100, &[0xA4, b'W', b'O']), [0.0, 0.5]);
            assert_eq!(press(200, &[0xA4, b'S', b'O', b'9']), [0.0, 0.375]);
            assert_eq!(press(300, &[0xA4, b'U', b'O', b'0']), [0.5, 0.5]);
            assert_eq!(press(400, &[0xA4, b'U', b'O', b'7', b'0']), [0.375, 0.625]);
            assert_eq!(press(500, &[0xA4, b'U', b'O', b'8', 1]), [0.5, 1.0]);
            assert_eq!(press(600, &[0xA4, b'U', b'O', 2]), [1.0, 0.625]);
            assert_eq!(press(700, b"UO"), [0.0; 2]);
            assert_eq!(press(800, &[0xA4, b'U']), [0.5, 0.0]);
        }
    }

    #[test]
    fn pressure_resets_between_routes_seats_and_blocked_contexts() {
        let b = stock_bindings();
        let mut mouse = Mouse::default();
        let at = Instant::now();
        let mut press = |ms, seat, paired, available| {
            let keys = &[0xA4, b'U', b'O', b'8', b'9'];
            let sample = pressure_sample(&mut mouse, &b, at + Duration::from_millis(ms), seat, paired, available, keys);
            [sample.pad.left_trigger, sample.pad.right_trigger]
        };
        assert_eq!(press(0, Seat::None, false, true), [0.5; 2]);
        assert_eq!(press(100, Seat::None, false, true), [0.625, 0.375]);
        assert_eq!(press(200, Seat::None, true, true), [0.5; 2]);
        assert_eq!(press(300, Seat::None, true, true), [0.625, 0.375]);
        assert_eq!(press(400, Seat::None, false, true), [0.5; 2]);
        assert_eq!(press(500, Seat::None, false, true), [0.625, 0.375]);
        assert_eq!(press(600, Seat::Driver, false, true), [0.5; 2]);
        assert_eq!(press(700, Seat::Driver, false, true), [0.625, 0.375]);
        assert_eq!(press(800, Seat::Passenger, false, true), [0.5; 2]);
        assert_eq!(press(900, Seat::Passenger, false, false), [0.0; 2]);
        assert_eq!(press(1000, Seat::None, true, false), [0.0; 2]);
        assert_eq!(press(1100, Seat::Passenger, false, true), [0.5; 2]);
    }

    #[test]
    fn adjusted_pressure_never_becomes_a_retained_digital_tap() {
        let b = stock_bindings();
        let at = Instant::now();
        for (seat, paired) in [(Seat::None, true), (Seat::None, false), (Seat::Driver, false)] {
            let mut mouse = Mouse::default();
            let mut taps = super::super::taps::Taps::default();
            let mut press = |ms, keys: &[u8]| {
                let s = pressure_sample(&mut mouse, &b, at + Duration::from_millis(ms), seat, paired, true, keys);
                let pad = taps.poll(s.pad, s.retain_taps, ms * 1000);
                [pad.left_trigger, pad.right_trigger]
            };
            assert_eq!(press(0, &[0xA4, b'U', b'O']), [0.5; 2]);
            assert_eq!(press(100, &[0xA4, b'U', b'O', b'8', b'0']), [0.625; 2]);
            assert_eq!(press(200, &[]), [0.0; 2]);
        }
    }

    #[test]
    fn light_triggers_leave_no_press_on_exit_or_focus_reset() {
        let mut mouse = Mouse::default();
        let b = stock_bindings();
        let at = Instant::now();
        assert_eq!(trigger_sample(&mut mouse, &b, at, true, &[b'U', b'O', 1]), [0.5; 2]);
        assert_eq!(trigger_sample(&mut mouse, &b, at, false, &[b'U', b'O', 1]), [0.0; 2]);
        assert_eq!(trigger_sample(&mut mouse, &b, at, false, b"UO"), [0.0; 2]);
        assert_eq!(trigger_sample(&mut mouse, &b, at, false, &[1]), [0.0, 1.0]);
        assert_eq!(trigger_sample(&mut mouse, &b, at, true, b"UO"), [0.5; 2]);
        // sample resets Mouse on focus loss, settings and window changes.
        mouse = Mouse::default();
        assert_eq!(trigger_sample(&mut mouse, &b, at, true, &[]), [0.0; 2]);
        assert_eq!(trigger_sample(&mut mouse, &b, at, false, &[2]), [1.0, 0.0]);
    }

    #[test]
    fn manual_light_triggers_require_the_stick_modifier_and_preserve_clicks() {
        let mut mouse = Mouse::default();
        let b = stock_bindings();
        let mut press = |vks: &[u8]| trigger_sample(&mut mouse, &b, Instant::now(), false, vks);
        assert_eq!(press(b"UO"), [0.0; 2]);
        assert_eq!(press(&[0xA4, b'U', b'O']), [0.5; 2]);
        assert_eq!(press(&[0xA5, b'O']), [0.0, 0.5]);
        assert_eq!(press(&[0xA4, b'U', 1]), [0.5, 1.0]);
        assert_eq!(press(&[0xA4, b'O', 1]), [0.0, 1.0]);
        assert_eq!(press(&[0xA4, 1, 2]), [1.0; 2]);
        assert_eq!(press(&[0xA4, 9, b'U']), [0.0; 2]);
        assert_eq!(press(&[0xA4, 13, b'O']), [0.0; 2]);
        assert_eq!(press(b"UO"), [0.0; 2]);
        let custom = parse("LT = Mouse2\nRT = Mouse1\nRightStickMouse = P").unwrap();
        assert_eq!(trigger_sample(&mut mouse, &custom, Instant::now(), false, b"PUO"), [0.5; 2]);
    }

    #[test]
    fn pressure_respects_generic_and_sided_ctrl_stick_modifiers() {
        for (binding, key) in [("Ctrl", 0xA2), ("Ctrl", 0xA3), ("LCtrl", 0xA2), ("RCtrl", 0xA3)] {
            let b = parse(&format!("LT = Mouse2\nRT = Mouse1\nRightStickMouse = {binding}")).unwrap();
            let mut mouse = Mouse::default();
            for seat in [Seat::None, Seat::Driver] {
                let mut press = |vk| {
                    pressure_sample(&mut mouse, &b, Instant::now(), seat, false, true, &[vk, b'O']).pad.right_trigger
                };
                assert_eq!(press(key), 0.5);
                if binding != "Ctrl" {
                    assert_eq!(press(key ^ 1), 0.0);
                }
            }
        }
    }

    #[test]
    fn shortcuts_block_pressure_without_changing_manual_stick_semantics() {
        let b = stock_bindings();
        let at = Instant::now();
        for paired in [false, true] {
            for shortcut in [0xA2, 0xA3, 0x09, 0x0D] {
                let mut mouse = Mouse::default();
                let mut press = |ms, vks: &[u8]| {
                    trigger_sample(&mut mouse, &b, at + Duration::from_millis(ms), paired, vks)
                };
                assert_eq!(press(0, &[0xA4, b'U', b'O']), [0.5; 2]);
                assert_eq!(press(100, &[0xA4, b'U', b'O', b'8', b'9']), [0.625, 0.375]);
                assert_eq!(press(200, &[0xA4, shortcut, b'U', b'O', b'8', b'9']), [0.0; 2]);
                assert_eq!(press(300, &[0xA4, b'U', b'O']), [0.5; 2]);
            }
        }
        let disabled = parse("LT = Mouse2\nRT = Mouse1\nRightStickMouse = none").unwrap();
        let mut mouse = Mouse::default();
        assert_eq!(trigger_sample(&mut mouse, &disabled, at, false, &[0xA4, b'U', b'O']), [0.0; 2]);
        assert_eq!(trigger_sample(&mut mouse, &disabled, at, true, b"UO"), [0.5; 2]);
    }

    #[test]
    fn trigger_trim_yields_per_direction_and_ignores_numpad_keys() {
        let b = parse("LT = Mouse2\nRT = Mouse1\nA = 7\nHorn = 0\nRightStickMouse = P").unwrap();
        let mut mouse = Mouse::default();
        let at = Instant::now();
        let mut press = |ms, vks: &[u8]| {
            pressure_sample(&mut mouse, &b, at + Duration::from_millis(ms), Seat::None, false, true, vks).pad
        };
        let _ = press(0, b"PUO");
        let p = press(100, b"PUO70");
        assert_eq!((p.left_trigger, p.right_trigger, p.buttons), (0.5, 0.5, A));
        let p = press(200, b"PUO89");
        assert_eq!((p.left_trigger, p.right_trigger), (0.625, 0.375));
        let p = press(300, &[b'P', b'U', b'O', 0x68, 0x69]);
        assert_eq!((p.left_trigger, p.right_trigger), (0.625, 0.375));

        let b = parse("LT = Mouse2\nRT = Mouse1\nMoveLeft = 8\nQuickThrow = 9\nFocus = 7\nAircraftGear = 0").unwrap();
        assert_eq!(b.trigger_trim, [[0; 2]; 2]);
        let b = parse("LT = none\nRT = Mouse1\nRightStickMouse = 9").unwrap();
        assert_eq!(b.trigger_trim, [[0, 0], [0, b'0']]);
        let b = parse("LT = Mouse2\nRT = none\nSprint = 8").unwrap();
        assert_eq!(b.trigger_trim, [[b'7', 0], [0, 0]]);
    }

    #[test]
    fn light_triggers_yield_to_bindings_and_disabled_axes_per_side() {
        for assignment in [
            "A = Enter, U", "LookLeft = U", "Sprint = U", "Focus = U", "Horn = U",
            "RightStickMouse = U", "AircraftPitchBack = U", "QuickThrow = U", "RT = U",
        ] {
            let b = parse(&format!("LT = Mouse2\nRT = Mouse1\n{assignment}")).unwrap();
            assert_eq!(b.light_triggers, [0, b'O'], "{assignment}");
        }
        let b = parse("LT = Mouse2\nRT = Mouse1\nX = O").unwrap();
        assert_eq!(b.light_triggers, [b'U', 0]);
        assert_eq!(parse("LT = none\nRT = Mouse1").unwrap().light_triggers, [0, b'O']);
        assert_eq!(parse("LT = Mouse2\nRT = none").unwrap().light_triggers, [b'U', 0]);
    }

    #[test]
    fn leaving_the_drill_suppresses_only_a_trigger_held_across_the_transition() {
        let mut analog = AnalogTriggers::default();
        let at = Instant::now();
        let b = stock_bindings();
        analog.step(at, TriggerMode::Scripted, [false, true], [None; 2]);
        let mut press = |held: [bool; 2]| {
            analog.step(at, TriggerMode::Off, held, [None; 2]);
            let foot = GameplayControls { blocked_triggers: analog.held_over, ..Default::default() };
            let pad = eval_pad(
                &b, |vk| (vk == 2 && held[0]) || (vk == 1 && held[1]), &[], Seat::None, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], foot,
            );
            (pad.left_trigger, pad.right_trigger)
        };
        assert_eq!(press([true, true]), (1.0, 0.0));
        assert_eq!(press([false, false]), (0.0, 0.0));
        assert_eq!(press([false, true]), (0.0, 1.0));
    }

    #[test]
    fn mouse_press_between_polls_reaches_both_consumers_once() {
        let buttons = MouseButtons::default();
        buttons.note(2, true, 0);
        buttons.note(2, false, 1);
        for reader in [PAD_PRESS, AIM_PRESS] {
            assert_eq!(buttons.take(reader, 2), 1 << 2);
            assert_eq!(buttons.take(reader, 2), 0);
        }
        buttons.note(2, true, 0);
        for reader in [AIM_PRESS, PAD_PRESS, PAD_PRESS, AIM_PRESS] {
            assert_eq!(buttons.take(reader, 2), 1 << 2);
        }
        buttons.note(2, false, 1);
        assert_eq!(buttons.take(PAD_PRESS, 2), 0);
    }

    #[test]
    fn a_release_the_window_missed_does_not_hold_the_button() {
        let buttons = MouseButtons::default();
        let bindings = stock_bindings();
        let mut taps = super::super::taps::Taps::default();
        let mut triggers = |physical, now, real_lt| {
            let mask = buttons.poll_pad(physical, now);
            let pad = eval_pad(
                &bindings, |vk| is_mouse_button(vk) && mask & (1 << vk) != 0, &[], Seat::None, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            );
            let host = PadState { left_trigger: real_lt, ..PadState::default() };
            let pad = super::super::with_keys(host, &taps.poll(pad, true, now));
            taps.read(pad);
            (pad.left_trigger, pad.right_trigger)
        };
        let (left, right) = (1 << 1, 1 << 2);
        buttons.note(2, true, 0);
        buttons.note(1, true, 0);
        assert_eq!(triggers(left | right, 1, 0.25), (1.0, 1.0));
        assert_eq!(buttons.take(AIM_PRESS, 1), left | right);

        // No WM_RBUTTONUP. LT follows the physical pad again while Mouse1 holds RT.
        assert_eq!(triggers(left, 2, 0.25), (0.25, 1.0));
        assert_eq!(buttons.take(AIM_PRESS, 2), left);
        assert_eq!(triggers(left, TAP_KEEP_US + 1, 0.0), (0.0, 1.0));
        assert_eq!(buttons.take(AIM_PRESS, TAP_KEEP_US + 1), left);
        assert_eq!(triggers(0, TAP_KEEP_US + 2, 0.0), (0.0, 0.0));
        assert_eq!(buttons.take(AIM_PRESS, TAP_KEEP_US + 2), 0);
    }

    #[test]
    fn refocus_between_polls_discards_unread_digital_lt_before_pad_merge() {
        use super::super::{
            GAMEPAD_KIND, Hub, PAD, S_OK, Value, current_reading, gamepad_state, host, reading_release, with_keys,
        };

        // Threadless hub. Poll the mapped mouse independently of the title's reads.
        let hub = Hub::new(Box::new(host::Host::default()));
        let buttons = MouseButtons::default();
        let mut mouse = Mouse::default();
        let b = stock_bindings();
        let at = Instant::now();
        let mut poll = |ms: u64, physical| {
            let now = ms * 1000;
            let mut state = hub.state();
            mouse.sync_window(1, &buttons, &mut state.taps);
            let mask = buttons.poll_pad(physical, now);
            let keys: &[u8] = if mask & (1 << 2) != 0 { &[2] } else { &[] };
            let time = at + Duration::from_millis(ms);
            let s = pressure_sample(&mut mouse, &b, time, Seat::None, false, true, keys);
            let typed = state.taps.poll(s.pad, s.retain_taps, now);
            let physical_pad = PadState { left_trigger: 0.25, ..PadState::default() };
            let merged = with_keys(physical_pad, &typed);
            state.update(&hub.devices, PAD, Some(Value::Pad(merged)), now, &mut Vec::new());
            merged.left_trigger
        };
        let read_lt = || {
            let mut out = std::ptr::null();
            assert_eq!(current_reading(&hub.object, GAMEPAD_KIND, &hub.devices[PAD], &mut out), S_OK);
            let mut pad = PadState::default();
            assert!(gamepad_state(out.cast(), &mut pad));
            reading_release(out.cast());
            pad.left_trigger
        };

        // Release outside the window and return to the same HWND before the next poll.
        buttons.note(2, true, 0);
        assert_eq!(poll(0, 1 << 2), 1.0); // Sampled, still unread by the title.
        buttons.lose_focus();
        poll(8, 0);
        assert_eq!(read_lt(), 0.25);

        // With uninterrupted focus the same unread click survives until one read.
        buttons.note(2, true, 16_000);
        poll(16, 1 << 2);
        buttons.note(2, false, 17_000);
        poll(24, 0);
        assert_eq!(read_lt(), 1.0);
        poll(32, 0);
        assert_eq!(read_lt(), 0.25);

        // A fresh click on return must be retained even on the reset poll.
        buttons.lose_focus();
        buttons.note(2, true, 34_000);
        buttons.note(2, false, 35_000);
        poll(40, 0);
        poll(48, 0);
        assert_eq!(read_lt(), 1.0);
        poll(56, 0);
        assert_eq!(read_lt(), 0.25);
    }

    #[test]
    fn refocus_between_polls_discards_scripted_pressure_before_pad_merge() {
        let buttons = MouseButtons::default();
        let mut mouse = Mouse::default();
        let mut taps = Taps::default();
        let b = stock_bindings();
        let at = Instant::now();
        let mut poll = |ms, physical| {
            mouse.sync_window(1, &buttons, &mut taps);
            let mask = buttons.poll_pad(physical, ms * 1000);
            let keys: &[u8] = if mask & (1 << 2) != 0 { &[2] } else { &[] };
            let now = at + Duration::from_millis(ms);
            let s = pressure_sample(&mut mouse, &b, now, Seat::None, true, true, keys);
            let host = PadState { left_trigger: 0.25, ..PadState::default() };
            super::super::with_keys(host, &s.pad).left_trigger
        };
        buttons.note(2, true, 0);
        for ms in (0..1300).step_by(100) {
            poll(ms, 1 << 2);
        }
        assert_eq!(poll(1300, 1 << 2), 1.0);
        // No background poll, no WM_RBUTTONUP, same foreground window.
        buttons.lose_focus();
        assert_eq!(poll(1308, 0), 0.25);
        assert_eq!(buttons.take(AIM_PRESS, 1_308_000), 0);
        buttons.note(2, true, 1_309_000);
        assert!((poll(1408, 1 << 2) - 0.08).abs() < 1e-6);
    }

    #[test]
    fn scripted_mouse_release_decays_and_hands_back_each_trigger() {
        use larp_core::pad::PadControl;
        for (lt, binding) in [(2, "Mouse2"), (5, "Mouse4")] {
            let b = parse(&format!(
                "NativeAim = 1\nNativeActions = 1\nKeyboardDriving = 1\nLT = {binding}\nRT = Mouse1"
            )).unwrap();
            assert!(bound_keys_of(&b).contains(&(PadControl::LeftTrigger, vec![lt])));
            for missed_up in [false, true] {
                let buttons = MouseButtons::default();
                let mut mouse = Mouse::default();
                let mut taps = super::super::taps::Taps::default();
                let at = Instant::now();
                let mut poll = |ms, physical, scripted| {
                    let mask = buttons.poll_pad(physical, ms * 1000);
                    let keys: Vec<_> = [lt, 1].into_iter()
                        .filter(|vk| mask & (1 << *vk) != 0)
                        .collect();
                    let now = at + Duration::from_millis(ms);
                    let s = pressure_sample(&mut mouse, &b, now, Seat::None, scripted, true, &keys);
                    let typed = taps.poll(s.pad, s.retain_taps, ms * 1000);
                    let host = PadState { left_trigger: 0.25, ..PadState::default() };
                    let pad = super::super::with_keys(host, &typed);
                    taps.read(pad);
                    (pad.left_trigger, pad.right_trigger)
                };
                let both = (1 << lt) | (1 << 1);
                buttons.note(lt, true, 0);
                buttons.note(1, true, 0);
                for ms in (0..1300).step_by(100) {
                    poll(ms, both, true);
                }
                assert_eq!(poll(1300, both, true), (1.0, 1.0));
                if !missed_up {
                    buttons.note(lt, false, 1_301_000);
                }
                let (left, right) = poll(1400, 1 << 1, true);
                assert!((left - 0.94).abs() < 1e-6);
                assert_eq!(right, 1.0);
                for ms in (1500..3000).step_by(100) {
                    poll(ms, 1 << 1, true);
                }
                assert_eq!(poll(3000, 1 << 1, true), (0.25, 1.0));
                // The drill ends while RT is held. Only a new press may fire.
                assert_eq!(poll(3008, 1 << 1, false), (0.25, 0.0));
                assert_eq!(poll(3016, 0, false), (0.25, 0.0));
                buttons.note(1, true, 3_017_000);
                assert_eq!(poll(3024, 1 << 1, false), (0.25, 1.0));
            }
        }
    }

    #[test]
    fn missed_mouse_up_keeps_only_unread_taps() {
        for aim_first in [false, true] {
            let buttons = MouseButtons::default();
            buttons.note(2, true, 0);
            if aim_first {
                assert_eq!(buttons.take(AIM_PRESS, 1), 1 << 2);
            }
            // Press inside and release outside the window between two pad polls.
            assert_eq!(buttons.poll_pad(0, 2), 1 << 2);
            assert_eq!(buttons.poll_pad(0, 3), 0);
            assert_eq!(buttons.take(AIM_PRESS, 3), if aim_first { 0 } else { 1 << 2 });
            assert_eq!(buttons.take(AIM_PRESS, 4), 0);
        }
        let buttons = MouseButtons::default();
        buttons.note(2, true, 0);
        assert_eq!(buttons.poll_pad(0, TAP_KEEP_US + 1), 0);
        assert_eq!(buttons.take(AIM_PRESS, TAP_KEEP_US + 1), 0);
        buttons.note(5, true, TAP_KEEP_US + 2);
        buttons.clear();
        assert_eq!(buttons.poll_pad(0, TAP_KEEP_US + 3), 0);
        assert_eq!(buttons.take(AIM_PRESS, TAP_KEEP_US + 3), 0);
    }

    #[test]
    fn stale_clicks_expire_individually_and_focus_loss_clears_both_readers() {
        let buttons = MouseButtons::default();
        buttons.note(1, true, 0);
        buttons.note(1, false, 1);
        buttons.note(2, true, 100);
        buttons.note(2, false, 101);
        buttons.note(5, true, 0);
        assert_eq!(buttons.take(PAD_PRESS, TAP_KEEP_US + 1), (1 << 2) | (1 << 5));
        assert_eq!(buttons.take(AIM_PRESS, TAP_KEEP_US + 101), 1 << 5);
        buttons.note(6, true, TAP_KEEP_US + 102);
        buttons.clear();
        for reader in [AIM_PRESS, PAD_PRESS] {
            assert_eq!(buttons.take(reader, TAP_KEEP_US + 103), 0);
        }
    }

    #[test]
    fn vehicle_controls_survive_camera_changes_and_resume_after_override() {
        let bindings = stock_bindings();
        for driver in [Seat::Driver, Seat::BoatDriver] {
            for (key, expected) in [(b'W', (0.0, 1.0)), (b'S', (1.0, 0.0))] {
                for context in [
                    StickContext::Idle,
                    StickContext::Inferred,
                    StickContext::Radio,
                    StickContext::Minigame,
                    StickContext::Idle,
                ] {
                    let seat = control_seat(driver, true, false, context);
                    let pad = eval_pad(
                        &bindings, |vk| vk == key, &[], seat, false, false,
                        UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
                    );
                    let triggers = if context == StickContext::Minigame { (0.0, 0.0) } else { expected };
                    assert_eq!((pad.left_trigger, pad.right_trigger), triggers);
                }
            }
            assert_eq!(control_seat(driver, false, false, StickContext::Idle), Seat::None);
            assert_eq!(control_seat(driver, true, true, StickContext::Idle), Seat::None);
        }
    }

    #[test]
    fn sprint_prompt_prefers_the_key_that_confirms_in_menus() {
        let a_keys = |b: &Bindings| {
            bound_keys_of(b)
                .into_iter()
                .find(|(control, _)| *control == larp_core::pad::PadControl::A)
                .unwrap()
                .1
        };
        for (mode, fallback) in [("tap", true), ("holda", true), ("click", false), ("hold", false)] {
            let bindings = |a| {
                parse(&format!("MoveUp = W\nSprint = LShift\nSprintMode = {mode}\nA = {a}\n")).unwrap()
            };
            let b = bindings("Enter");
            let keys = a_keys(&b);
            assert_eq!(keys, if fallback { vec![13, 0xA0] } else { vec![13] });
            assert_eq!(a_keys(&bindings("none")), if fallback { vec![0xA0] } else { vec![] });
            assert_eq!(a_keys(&bindings("K, LShift, Enter")), vec![b'K', 0xA0, 13]);

            let menu = |pressed: &[KeyState]| {
                let held = |vk| key_held(pressed, vk);
                let (buttons, _) = Sprint::default().sample(&b, held, false, Instant::now());
                eval_pad(
                    &b, held, pressed, Seat::None, false, false, UiMode::Menu,
                    PadState::default(), buttons, [0.0; 2], GameplayControls::default(),
                ).buttons
            };
            assert_eq!(menu(&[ks(keys[0])]), A);
            assert_eq!(menu(&[]), 0);
            assert_eq!(menu(&[ks(b'W'), ks(0xA0)]), 0);
        }
    }

    #[test]
    fn sprint_taps_release_a_shared_key_before_layout_routing() {
        let b = parse("MoveUp = W\nSprint = Shift\nSprintMode = tap\nA = Shift, Enter\nX = Shift\n").unwrap();
        let mut sprint = Sprint::default();
        let start = Instant::now();
        let mut press = |ms, keys: &[KeyState], layout| {
            let held = |vk| key_held(keys, vk);
            let (buttons, sprint_tap_release) =
                sprint.sample(&b, held, true, start + Duration::from_millis(ms));
            eval_pad(
                &b, held, keys, Seat::None, false, false, UiMode::None, PadState::default(),
                buttons, [0.0; 2], GameplayControls { layout, sprint_tap_release, ..Default::default() },
            ).buttons
        };
        let stock = PadLayout::default();
        let alternate = PadLayout::with_routes(&[(6, 10)]);
        let moving = [ks(b'W'), ks(0xA0)];
        assert_eq!(press(0, &moving, stock), A | X);
        assert_eq!(press(70, &moving, stock), X);
        assert_eq!(press(80, &[ks(b'W'), ks(0xA0), ks(13)], stock), A | X);
        assert_eq!(press(159, &moving, alternate), X);
        assert_eq!(press(160, &moving, alternate), LEFT_STICK | X);
        assert_eq!(press(230, &[ks(0xA0)], stock), A | X);
        assert_eq!(press(240, &moving, stock), A | X);
    }

    #[test]
    fn sprint_taps_respect_modifier_sides_and_independent_a_keys() {
        let start = Instant::now();
        let gap = |a: &str, sprint_key: &str, keys: &[KeyState]| {
            let b = parse(&format!("MoveUp = W\nSprint = {sprint_key}\nSprintMode = tap\nA = {a}\n")).unwrap();
            let held = |vk| key_held(keys, vk);
            let mut sprint = Sprint::default();
            sprint.sample(&b, held, true, start);
            let (buttons, sprint_tap_release) = sprint.sample(&b, held, true, start + SPRINT_TAP_ON);
            eval_pad(
                &b, held, keys, Seat::None, false, false, UiMode::None, PadState::default(),
                buttons, [0.0; 2], GameplayControls { sprint_tap_release, ..Default::default() },
            ).buttons
        };
        let left = [ks(b'W'), ks(0xA0)];
        assert_eq!(gap("Shift", "LShift", &left), 0);
        assert_eq!(gap("LShift", "Shift", &left), 0);
        assert_eq!(gap("Shift", "LShift", &[ks(b'W'), ks(0xA0), ks(0xA1)]), A);
        assert_eq!(gap("Shift, Enter", "none", &left), A);
        assert_eq!(gap("Shift, Enter", "K", &[ks(b'W'), ks(0xA0), ks(b'K')]), A);
    }

    #[test]
    fn sprint_only_releases_a_during_enabled_tap_intervals() {
        let start = Instant::now();
        let mut b = parse("MoveUp = W\nSprint = Shift\nA = Shift, Enter\n").unwrap();
        let keys = [ks(b'W'), ks(0xA0)];
        let held = |vk| key_held(&keys, vk);
        for (mode, expected) in [
            ("tap", (0, true)),
            ("holda", (A, false)),
            ("click", (LEFT_STICK, false)),
            ("hold", (LEFT_STICK, false)),
        ] {
            let mut sprint = Sprint::default();
            b.sprint_mode = SprintMode::parse(mode).unwrap();
            sprint.sample(&b, held, true, start);
            assert_eq!(sprint.sample(&b, held, true, start + SPRINT_TAP_ON), expected);
            assert_eq!(sprint.sample(&b, held, false, start + SPRINT_TAP_ON), (0, false));
        }
    }

    #[test]
    fn custom_on_foot_buttons_and_labels_can_bypass_the_detected_layout() {
        let detected = PadLayout::with_routes(&[(6, 10), (10, 5), (5, 7), (7, 6)]);
        let keys = "LS = Shift\nA = Space, Enter\nB = Ctrl, Backspace\nX = R, X\n";
        for (setting, auto) in [("", false), ("AutoPadLayout = 1", true), ("AutoPadLayout = 0", false)] {
            let b = parse(&format!("{keys}{setting}")).unwrap();
            let layout = on_foot_layout(&b, detected);
            let caps = foot_caps(layout);
            let controls = GameplayControls { layout, ..Default::default() };
            let press = |vk, ui, radial| {
                let keys = [ks(vk)];
                eval_pad(
                    &b, |vk| key_held(&keys, vk), &keys, Seat::None, false, radial,
                    ui, PadState::default(), 0, [0.0; 2], controls,
                ).buttons
            };
            for (vk, literal, routed) in [
                (0x20, A, LEFT_STICK), (0xa0, LEFT_STICK, B), (0xa2, B, X), (b'R', X, A),
            ] {
                assert_eq!(press(vk, UiMode::None, false), if auto { routed } else { literal }, "{setting}");
                assert_eq!(press(vk, UiMode::Menu, false), literal);
                assert_eq!(press(vk, UiMode::None, true), literal);
            }
            if auto {
                assert_eq!(caps.foot_label(10), Some(6));
                assert_eq!(caps.foot_label(6), Some(7));
            } else {
                assert_eq!(caps, larp_game::prompts::KeyCapLayout::default());
            }
        }
    }

    #[test]
    fn an_unbound_reload_key_cannot_steal_the_last_jump_button() {
        let b = parse("AutoPadLayout = 1\nA = Shift\nB = none\nX = Space\nLS = Ctrl").unwrap();
        let standard = PadLayout::with_routes(&[(6, 10), (10, 5), (7, 6), (5, 7)]);
        let layout = on_foot_layout(&b, standard);
        assert_eq!(layout, PadLayout::default());
        assert_eq!(foot_caps(layout), larp_game::prompts::KeyCapLayout::default());
        assert_eq!(route_bits(layout, X), X);
    }

    #[test]
    fn rescans_keep_held_keys_and_prompts_on_one_layout_until_release() {
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let classic = PadLayout::default();
        let standard = PadLayout::with_routes(&[(6, 10), (10, 5), (7, 6), (5, 7)]);
        for (vk, from, to) in [(b'R', 5, 7), (0xa2, 10, 5), (0xa0, 6, 10), (0x20, 7, 6)] {
            let mut state = HeldLayout::default();
            let mut sample = |next, down: &[u8]| {
                let keys = down.iter().copied().map(ks).collect::<Vec<_>>();
                let held = |vk| key_held(&keys, vk);
                let layout = state.select(&b, Seat::None, on_foot_layout(&b, next), &keys, held);
                let caps = foot_caps(layout);
                let pad = eval_pad(
                    &b, held, &keys, Seat::None, false, false, UiMode::None, PadState::default(),
                    0, [0.0; 2], GameplayControls { layout, ..Default::default() },
                );
                (pad.buttons, caps.foot_label(to))
            };
            let routed = (PAD_SOURCES[usize::from(to)], Some(from));
            let literal = (PAD_SOURCES[usize::from(from)], None);
            assert_eq!(sample(standard, &[vk, b'W']), routed);
            for _ in 0..60 {
                assert_eq!(sample(classic, &[vk, b'W']), routed);
            }
            assert_eq!(sample(classic, b"W"), (0, None));
            assert_eq!(sample(classic, &[vk]), literal);
            assert_eq!(sample(standard, &[vk]), literal);
            assert_eq!(sample(standard, &[]), (0, Some(from)));
            assert_eq!(sample(standard, &[vk]), routed);
        }
    }

    #[test]
    fn rescans_distinguish_modifier_sides_sprint_gaps_and_vehicle_contexts() {
        let b = parse(&DEFAULT_BINDINGS_INI.replace("Sprint = none", "Sprint = Z")).unwrap();
        let classic = PadLayout::default();
        let standard = PadLayout::with_routes(&[(6, 10), (10, 5), (7, 6), (5, 7)]);
        let mut state = HeldLayout::default();
        let mut select = |seat, layout, vks: &[u8]| {
            let keys = vks.iter().copied().map(ks).collect::<Vec<_>>();
            state.select(&b, seat, layout, &keys, |vk| key_held(&keys, vk))
        };
        assert_eq!(select(Seat::None, classic, &[0xa0]), classic);
        assert_eq!(select(Seat::None, standard, &[0xa1]), standard);
        assert_eq!(select(Seat::None, standard, b"WZ"), standard);
        assert_eq!(select(Seat::None, classic, b"WZ"), standard, "sprint between taps");
        assert_eq!(select(Seat::None, classic, b"W"), classic);
        let driving = PadLayout::with_routes(&[(6, 7)]);
        assert_eq!(select(Seat::None, standard, b" "), standard);
        assert_eq!(select(Seat::Driver, driving, b" "), driving);
        assert_eq!(select(Seat::Driver, classic, b" "), driving);
        assert_eq!(select(Seat::Driver, classic, b"W"), classic);
    }

    #[test]
    fn on_foot_keys_follow_the_active_pad_layout() {
        let b = stock_bindings();
        let alternate = GameplayControls {
            layout: PadLayout::with_routes(&[(6, 10), (5, 7), (7, 6), (10, 5), (9, 8)]),
            ..Default::default()
        };
        let press = |vk, gameplay_controls| {
            let keys = [ks(vk)];
            eval_pad(
                &b, |vk| key_held(&keys, vk), &keys, Seat::None, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], gameplay_controls,
            )
        };
        assert_eq!(press(b'R', alternate).buttons, X);
        assert_eq!(press(0xa2, alternate).buttons, B);
        assert_eq!(press(0xa0, alternate).buttons, LEFT_STICK);
        assert_eq!(press(0x20, alternate).buttons, A);
        let aim = press(2, alternate);
        assert_eq!(aim.buttons, LEFT_SHOULDER);
        assert_eq!(aim.left_trigger, 0.0);
        assert_eq!(press(0x14, alternate).buttons, LEFT_STICK | RIGHT_STICK);

        let stock = GameplayControls::default();
        assert_eq!(press(b'R', stock).buttons, B);
        assert_eq!(press(0xa2, stock).buttons, LEFT_STICK);
        assert_eq!(press(2, stock).left_trigger, 1.0);
        assert_eq!(press(b'X', stock).buttons, X);
    }

    #[test]
    fn layout_routes_custom_actions_once_and_leaves_menu_and_quick_nav_literal() {
        let b = parse("A = K, Enter\nX = J\nLS = C\nB = L\nRT = Mouse1\nDpadDown = Down\n").unwrap();
        let controls = GameplayControls {
            layout: PadLayout::with_routes(&[(6, 10), (10, 5), (5, 7), (7, 6), (12, 11)]),
            ..Default::default()
        };
        let press = |keys: &[u8], ui, radial| {
            eval_pad(&b, |key| keys.contains(&key), &[], Seat::None, false, radial,
                ui, PadState::default(), 0, [0.0; 2], controls)
        };
        assert_eq!(press(&[b'K', b'C', 1], UiMode::None, false).buttons, LEFT_STICK | B | RIGHT_SHOULDER);
        assert_eq!(press(&[b'J', b'L'], UiMode::None, false).buttons, A | X);
        assert_eq!(press(&[b'J', 40], UiMode::None, false).buttons, DOWN | X);
        assert_eq!(press(&[13], UiMode::None, true).buttons, A);
        assert_eq!(press(&[13], UiMode::Menu, false).buttons, A);
        assert_eq!(press(&[b'K'], UiMode::None, false).buttons, LEFT_STICK);
        assert_eq!(press(&[], UiMode::None, false).buttons, 0);
        assert_eq!(press(&[b'K'], UiMode::None, false).buttons, LEFT_STICK);
    }

    #[test]
    fn keyboard_labels_and_input_agree_for_swapped_triggers_and_bumpers() {
        let layout = PadLayout::with_routes(&[(12, 11), (11, 12), (9, 8)]);
        let controls = GameplayControls { layout, ..Default::default() };
        let caps = larp_game::prompts::KeyCapLayout::foot(|source| layout.source(source));
        assert_eq!(controls.route(0, 0.0, 1.0), (RIGHT_SHOULDER, 0.0, 0.0));
        assert_eq!(caps.foot_label(11), Some(12));
        assert_eq!(controls.route(RIGHT_SHOULDER, 0.0, 0.0), (0, 0.0, 1.0));
        assert_eq!(caps.foot_label(12), Some(11));
        assert_eq!(controls.route(0, 1.0, 0.0), (LEFT_SHOULDER, 0.0, 0.0));
        assert_eq!(caps.foot_label(8), Some(9));
    }

    #[test]
    fn driving_actions_follow_the_layout_without_stealing_manual_stick_clicks() {
        let b = parse("Horn = H\nHandbrake = J\nLS = Num2\nMoveUp = W\nMoveDown = S\nRT = Mouse1\n").unwrap();
        let controls = GameplayControls {
            layout: PadLayout::with_routes(&[(10, 6), (6, 10), (12, 7), (11, 12)]),
            ..Default::default()
        };
        let caps = driving_caps(&b, Seat::Driver, controls.layout);
        assert_eq!(caps.driving_label(6), Some(10)); // A shows H (horn)
        assert_eq!(caps.driving_label(10), Some(6)); // L3 shows J (handbrake)
        assert_eq!(caps.driving_label(7), Some(12)); // X shows W (gas)
        assert_eq!(caps.driving_label(12), Some(11)); // RT shows Mouse1
        assert_eq!(caps.driving_label(11), None);
        let drive = |keys: &[u8]| {
            eval_pad(&b, |key| keys.contains(&key), &[], Seat::Driver, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], controls)
        };
        assert_eq!(drive(&[b'H']).buttons, A);
        assert_eq!(drive(&[b'J']).buttons, LEFT_STICK);
        assert_eq!(drive(&[0x62]).buttons, LEFT_STICK);
        let pad = drive(&[b'W', 1]);
        assert_eq!((pad.buttons, pad.right_trigger), (X, 1.0));
        assert_eq!(drive(&[b'S']).left_trigger, 1.0);
    }

    #[test]
    fn driving_partner_prompts_send_distinct_dpad_right_chords() {
        use larp_core::pad::PadControl as C;
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let normal = bound_keys_of(&b);
        let driving = driving_keys_of(&b);
        for (seat, a_key, x_key) in [(Seat::Driver, 0x20, b'X'), (Seat::Passenger, 0x10, 0x20)] {
            let caps = if seat == Seat::Driver {
                driving_caps(&b, seat, PadLayout::default())
            } else {
                larp_game::prompts::KeyCapLayout::default()
            };
            let prompt = |source, control| {
                let keys = if caps.driving_label(source) == Some(source) { &driving } else { &normal };
                keys.iter().find(|(c, _)| *c == control).unwrap().1[0]
            };
            let right = prompt(1, C::Right);
            assert_eq!(right, b'E');
            for (source, control, expected, button) in [
                (6, C::A, a_key, A), (7, C::X, x_key, X), (5, C::B, b'R', B),
            ] {
                let shown = prompt(source, control);
                assert_eq!(shown, expected, "{seat:?}");
                let keys = [ks(right), ks(key_sides(shown)[0])];
                let press = |keys: &[KeyState]| {
                    eval_pad(
                        &b, |vk| key_held(keys, vk), keys, seat, false, false,
                        UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
                    ).buttons
                };
                assert_eq!(press(&keys), RIGHT | button, "{seat:?}");
                assert_eq!(press(&keys[..1]), RIGHT);
            }
        }
    }

    #[test]
    fn driving_radial_wheel_uses_literal_buttons_without_lean_or_fire() {
        use larp_core::pad::PadControl as C;
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let normal = bound_keys_of(&b);
        let sample = |seat, wheel, ui, held: &[u8]| {
            let keys: Vec<_> = held.iter().copied().map(ks).collect();
            eval_pad(
                &b, |vk| key_held(&keys, vk), &keys, seat, false, wheel, ui,
                PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            )
        };
        for seat in [Seat::Driver, Seat::BoatDriver] {
            for (control, button) in [(C::X, X), (C::B, B), (C::A, A), (C::LeftStick, LEFT_STICK)] {
                let shown = normal.iter().find(|(c, _)| *c == control).unwrap().1[0];
                let vk = key_sides(shown)[0];
                let wheel = sample(seat, true, UiMode::None, &[vk, b'W']);
                assert_eq!((wheel.buttons, wheel.left_y, wheel.right_trigger), (button, 0.0, 1.0));
                assert_eq!(sample(seat, false, UiMode::Menu, &[vk]).buttons, button);
            }
            let released = sample(seat, true, UiMode::None, &[b'N', 1]);
            assert_eq!((released.buttons, released.right_trigger), (0, 0.0));
            let driving = sample(seat, false, UiMode::None, &[b'N', 1, 0xA0, 0x20]);
            let space = if seat == Seat::Driver { A } else { X };
            assert_eq!(driving.buttons, LEFT_STICK | RIGHT_SHOULDER | space);
            assert_eq!(driving.left_y, 1.0);
        }
    }

    #[test]
    fn motorcycle_x_prompt_holds_through_throttle_and_releases_independently() {
        use larp_core::pad::PadControl as C;
        // Motorcycles use the land driver seat. The hold ring doesn't
        // change the button, and W must keep driving throughout the hold.
        for (text, expected) in [
            (DEFAULT_BINDINGS_INI, b'X'),
            ("MoveUp = W\nHandbrake = J\nX = J, K", b'K'),
            ("MoveUp = W\nHandbrake = J\nHorn = Space\nX = Space, K", b'K'),
            ("MoveUp = W\nHandbrake = none\nX = LCtrl, Shift, WheelUp, P", b'P'),
        ] {
            let b = parse(text).unwrap();
            let caps = driving_caps(&b, Seat::Driver, PadLayout::default());
            assert_eq!(caps.driving_label(7), Some(7));
            let keys = driving_keys_of(&b);
            let shown = keys.iter().find(|(control, _)| *control == C::X).unwrap().1[0];
            assert_eq!(shown, expected);
            for held in [false, true, true, true, false] {
                let mut keys = vec![ks(b'W')];
                if held {
                    keys.push(ks(shown));
                }
                let pad = eval_pad(
                    &b, |vk| key_held(&keys, vk), &keys, Seat::Driver, false, false,
                    UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
                );
                assert_eq!(pad.buttons, if held { X } else { 0 });
                assert_eq!((pad.right_trigger, pad.left_trigger, pad.left_y), (1.0, 0.0, 0.0));
            }
        }
    }

    #[test]
    fn motorcycle_space_tracks_the_riding_layout_and_force_on_foot_override() {
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let classic = PadLayout::default();
        let moved = PadLayout::with_routes(&[(6, 7)]);
        for (layout, force_foot, button) in [(classic, false, A), (moved, false, X), (classic, true, X)] {
            let seat = control_seat(Seat::Driver, true, force_foot, StickContext::Idle);
            let keys = [ks(b'W'), ks(0x20)];
            let pad = eval_pad(
                &b, |vk| key_held(&keys, vk), &keys, seat, false, false, UiMode::None,
                PadState::default(), 0, [0.0; 2], GameplayControls { layout, ..Default::default() },
            );
            assert_eq!(pad.buttons, button);
            if force_foot {
                assert_eq!((pad.right_trigger, pad.left_y), (0.0, 1.0));
            } else {
                assert_eq!(pad.right_trigger, 1.0);
                let caps = driving_caps(&b, seat, layout);
                assert_eq!(caps.driving_label(layout.source(6)), Some(6));
            }
        }
    }

    #[test]
    fn moving_the_handbrake_frees_a_for_its_literal_key() {
        use larp_core::pad::{PadControl as C, VK_RETURN};
        use larp_game::prompts::LITERAL_A_SLOT;
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let layout = PadLayout::with_routes(&[(6, 7)]);
        let drive = |b: &Bindings, seat, ui, vk| {
            let keys = [ks(vk)];
            eval_pad(
                b, |key| key_held(&keys, key), &keys, seat, false, false, ui, PadState::default(),
                0, [0.0; 2], GameplayControls { layout, ..Default::default() },
            )
        };
        let keys = driving_keys_of(&b);
        assert!(keys.contains(&(C::A, vec![0x20])));
        assert!(keys.contains(&(LITERAL_A_SLOT, vec![VK_RETURN])));
        let caps = driving_caps(&b, Seat::Driver, layout);
        assert_eq!(caps.driving_label(7), Some(6));
        assert_eq!(caps.driving_label(6), Some(6));
        assert_eq!(caps, larp_game::prompts::KeyCapLayout::driving_with_literals(
            |from| Some(layout.source(from)), &[6],
        ));
        assert_eq!(drive(&b, Seat::Driver, UiMode::None, 0x20).buttons, X);
        assert_eq!(drive(&b, Seat::Driver, UiMode::None, VK_RETURN).buttons, A);
        let shift = drive(&b, Seat::Driver, UiMode::None, 0xA0);
        assert_eq!((shift.buttons, shift.left_y), (0, 1.0));

        let normal = bound_keys_of(&b);
        assert!(normal.contains(&(C::A, vec![0x10, VK_RETURN])));
        for (seat, ui) in [(Seat::Passenger, UiMode::None), (Seat::Driver, UiMode::Menu)] {
            assert_eq!(drive(&b, seat, ui, 0xA0).buttons, A);
            assert_eq!(drive(&b, seat, ui, 0x20).buttons, X);
        }
        assert_eq!(driving_caps(&b, Seat::BoatDriver, layout).driving_label(6), Some(6));
        assert_eq!(drive(&b, Seat::BoatDriver, UiMode::None, 0x20).buttons, X);

        let b = parse("Handbrake = J\nHorn = H\nSprint = P\nA = Shift, J, H, Ctrl, WheelDown, K, L").unwrap();
        assert!(driving_keys_of(&b).contains(&(LITERAL_A_SLOT, vec![b'K', b'L'])));
        assert_eq!(driving_caps(&b, Seat::Driver, layout), caps);
        assert_eq!(drive(&b, Seat::Driver, UiMode::None, b'K').buttons, A);
        assert_eq!(drive(&b, Seat::Driver, UiMode::None, b'J').buttons, X);
        for action in [4, 10, 9, 11, 12] {
            let claimed = PadLayout::with_routes(&[(6, 7), (action, 6)]);
            assert_eq!(driving_caps(&b, Seat::Driver, claimed).driving_label(6), Some(action));
        }
        let ambiguous = PadLayout::with_routes(&[(6, 7), (10, 6), (12, 6)]);
        assert_eq!(driving_caps(&b, Seat::Driver, ambiguous).driving_label(6), None);
        for text in ["Handbrake = none\nA = Enter", "A = none", "A = Ctrl, Space, WheelUp"] {
            let b = parse(text).unwrap();
            assert_eq!(driving_caps(&b, Seat::Driver, layout).driving_label(6), None);
        }
    }

    #[test]
    fn literal_driving_prompts_skip_lean_and_horn_even_without_a_handbrake() {
        use larp_core::pad::{PadControl as C, VK_RETURN};
        for (seat, text) in [
            (Seat::BoatDriver, DEFAULT_BINDINGS_INI),
            (Seat::Driver, "Handbrake = none\nA = Shift, Enter\nX = Space, X"),
        ] {
            let b = parse(text).unwrap();
            let caps = driving_caps(&b, seat, PadLayout::default());
            assert_eq!(caps.driving_label(6), Some(6));
            assert_eq!(caps.driving_label(7), None); // Space remains usable
            let keys = driving_keys_of(&b);
            let shown = keys.iter().find(|(c, _)| *c == larp_game::prompts::LITERAL_A_SLOT).unwrap().1[0];
            assert_eq!(shown, VK_RETURN);
            for (vk, buttons, lean) in [(0xA0, 0, 1.0), (shown, A, 0.0), (0x20, X, 0.0)] {
                let pad = flight_pad(&b, &[vk], seat, UiMode::None);
                assert_eq!((pad.buttons, pad.left_y), (buttons, lean));
            }
            assert_eq!(flight_pad(&b, &[], seat, UiMode::None), PadState::default());
        }
        let b = parse("Horn = H\nB = H, R\nX = Ctrl, K").unwrap();
        let keys = driving_keys_of(&b);
        assert!(keys.contains(&(C::B, vec![b'R'])));
        assert!(keys.contains(&(C::X, vec![b'K'])));
        for seat in [Seat::Driver, Seat::BoatDriver] {
            let caps = driving_caps(&b, seat, PadLayout::default());
            assert_eq!(caps.driving_label(5), Some(5));
            assert_eq!(caps.driving_label(7), Some(7));
            assert_eq!(flight_pad(&b, b"HRK", seat, UiMode::None).buttons, LEFT_STICK | B | X);
        }
    }

    #[test]
    fn land_handbrake_fallbacks_respect_custom_bindings_and_explicit_routes() {
        use larp_core::pad::PadControl as C;
        let b = parse("Handbrake = J\nHorn = H\nX = J, Shift, H, WheelUp, K, L\nB = J, R\n").unwrap();
        let keys = driving_keys_of(&b);
        assert!(keys.contains(&(C::X, vec![b'K', b'L'])));
        assert!(keys.contains(&(C::B, vec![b'R'])));
        let caps = driving_caps(&b, Seat::Driver, PadLayout::default());
        assert_eq!(caps.driving_label(7), Some(7));
        assert_eq!(caps.driving_label(5), Some(5));
        let boat = driving_caps(&b, Seat::BoatDriver, PadLayout::default());
        assert_eq!(boat.driving_label(7), None);
        assert_eq!(boat.driving_label(5), None);
        for action in [6, 10, 4, 11, 9, 12] {
            let layout = PadLayout::with_routes(&[(action, 7)]);
            assert_eq!(driving_caps(&b, Seat::Driver, layout).driving_label(7), Some(action));
        }
        for text in ["X = none", "X = Space", "X = Space, Ctrl, WheelUp"] {
            let b = parse(text).unwrap();
            assert!(driving_keys_of(&b).contains(&(C::X, Vec::new())));
        }
        for text in ["X = none", "X = Space, X\nHandbrake = none", "X = Space, X\nHandbrake = J"] {
            let b = parse(text).unwrap();
            assert_eq!(driving_caps(&b, Seat::Driver, PadLayout::default()).driving_label(7), None);
        }
    }

    #[test]
    fn driving_caps_are_sourced_from_the_players_bindings() {
        use larp_core::pad::PadControl as C;
        let b = parse("Horn = none\nLS = Ctrl, Num2\nHandbrake = Z\nMoveUp = I\nMoveDown = K\nRT = P, Mouse5\n").unwrap();
        let caps = driving_keys_of(&b);
        let keys = |control| caps.iter().find(|(c, _)| *c == control).unwrap().1.clone();
        assert_eq!(keys(C::LeftStick), [0x62]);
        assert_eq!(keys(C::A), [b'Z']);
        assert_eq!(keys(C::LeftTrigger), [b'K']);
        assert_eq!(keys(C::RightTrigger), [b'I']);
        assert_eq!(keys(C::RightShoulder), [6]);

        let bumper = |text| {
            let b = parse(text).unwrap();
            let pad = eval_pad(
                &b, |vk| vk == b'Q', &[], Seat::Driver, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            );
            assert_eq!(pad.buttons, RIGHT_SHOULDER);
            driving_keys_of(&b).into_iter().find(|(c, _)| *c == C::RightShoulder).unwrap().1
        };
        assert_eq!(bumper("RT = P\nRB = Q\nMoveUp = W"), [b'Q']);
        assert_eq!(bumper("RT = Mouse5\nRB = Q, Mouse5, Ctrl"), [6, b'Q']);
    }

    #[test]
    fn boat_fire_can_use_the_land_handbrake_key_and_its_cap() {
        use larp_core::pad::PadControl as C;
        let b = parse("RT = P\nRB = Space\nHandbrake = Space\n").unwrap();
        let drive = |seat, layout| {
            let pad = eval_pad(
                &b, |vk| vk == 0x20, &[], seat, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls { layout, ..Default::default() },
            );
            (pad.buttons, driving_caps(&b, seat, layout))
        };
        assert!(driving_keys_of(&b).contains(&(C::A, vec![0x20])));
        let (buttons, caps) = drive(Seat::Driver, PadLayout::default());
        assert_eq!(buttons, A);
        assert_eq!(caps.driving_label(6), Some(6));
        let (buttons, caps) = drive(Seat::BoatDriver, PadLayout::default());
        assert_eq!(buttons, RIGHT_SHOULDER);
        assert_eq!(caps.driving_label(11), Some(6));
        assert_eq!(caps.driving_label(6), None);
        let (buttons, caps) = drive(Seat::BoatDriver, PadLayout::with_routes(&[(11, 7)]));
        assert_eq!(buttons, X);
        assert_eq!(caps.driving_label(7), Some(6));
        assert_eq!(caps.driving_label(11), None);

        let b = parse("RT = Mouse1\nRB = Space\nHandbrake = Space\n").unwrap();
        let caps = driving_caps(&b, Seat::BoatDriver, PadLayout::default());
        assert_eq!(caps.driving_label(11), Some(11)); // mouse still takes priority
    }

    #[test]
    fn remapped_mouse_aim_and_fire_are_separate_from_vehicle_throttle() {
        let b = parse(
            "MoveUp = W\nMoveDown = S\nLT = Mouse4, K\nRT = Mouse5\nVehicleAim = Mouse4\n",
        ).expect("custom vehicle bindings parse");
        let drive = |held_keys: &[u8], seat| {
            eval_pad(
                &b, |vk| held_keys.contains(&vk), &[], seat, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            )
        };
        for seat in [Seat::Driver, Seat::BoatDriver] {
            let aim = drive(&[5, b'W'], seat);
            assert_eq!((aim.buttons, aim.left_trigger, aim.right_trigger), (0, 0.0, 1.0));
            let fire = drive(&[6, b'S'], seat);
            assert_eq!((fire.buttons, fire.left_trigger, fire.right_trigger), (RIGHT_SHOULDER, 1.0, 0.0));
            assert_eq!(drive(&[1], seat).buttons, 0);
            assert_eq!(drive(&[b'K'], seat).left_trigger, 1.0);
        }
    }

    #[test]
    fn parse_supports_extended_keys_and_vehicle_options() {
        let b = parse(
            "KeyboardDriving = 0\n\
             VehicleAutoCenter = off\n\
             Focus = CapsLock, Mouse4\n\
             Handbrake = none\n\
             AircraftYawLeft = Mouse4\n\
             AircraftYawRight = Mouse5\n\
             RightStickMouse = LAlt\n",
        )
        .expect("extended bindings parse");
        assert!(!b.vehicle.keyboard_driving);
        assert_eq!(b.vehicle.auto_center, AutoCenterMode::Off);
        assert_eq!(b.focus, vec![0x14, 5]);
        assert_eq!(b.handbrake, 0);
        assert_eq!(b.aircraft_yaw_left, 5);
        assert_eq!(b.aircraft_yaw_right, 6);
        assert_eq!(b.right_stick_mouse, 0xA4);
    }

    #[test]
    fn driving_separates_horn_and_lean_and_keeps_non_modifier_ls() {
        let press = |b: &Bindings, vk| {
            let keys = [ks(vk)];
            eval_pad(
                b, |key| key_held(&keys, key), &keys, Seat::Driver, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            )
        };
        for ctrl in [0xA2, 0xA3] {
            let pad = press(&stock_bindings(), ctrl);
            assert_eq!(pad.buttons, 0);
            assert_eq!(pad.left_y, -1.0);
        }
        let custom = parse("LS = Shift\nA = Shift\n").unwrap();
        assert_eq!(press(&custom, 0xA0).buttons, 0);
        let stock = stock_bindings();
        let horn = press(&stock, b'N');
        assert_eq!(horn.buttons, LEFT_STICK);
        assert_eq!(horn.left_y, 0.0);
        assert_eq!(press(&parse("Horn = none").unwrap(), b'N').buttons, 0);
        assert_eq!(press(&parse("Horn = P").unwrap(), b'P').buttons, LEFT_STICK);
        let foot = |vk| {
            let keys = [ks(vk)];
            eval_pad(
                &stock, |key| key_held(&keys, key), &keys, Seat::None, false, false,
                UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default(),
            )
        };
        assert_eq!(foot(b'N').buttons, 0);
        assert_eq!(foot(0xA2).buttons, LEFT_STICK);
        assert_eq!(press(&custom, 0xA2).buttons, 0);
        for text in ["Y = N", "Y = 0x4E"] {
            let legacy = parse(text).unwrap();
            assert_eq!(legacy.horn, 0);
            assert_eq!(press(&legacy, b'N').buttons, Y);
        }
        assert_eq!(parse("MoveUp = N").unwrap().horn, 0);
        assert_eq!(parse("Headlights = N").unwrap().horn, 0);
        assert_eq!(parse("Y = N\nHorn = N").unwrap().horn, b'N');
        let sides = parse("Horn = LCtrl\nHandbrake = LShift").unwrap();
        for (vk, button, lean) in [(0xA2, LEFT_STICK, 0.0), (0xA3, 0, -1.0), (0xA0, A, 0.0), (0xA1, 0, 1.0)] {
            let pad = press(&sides, vk);
            assert_eq!((pad.buttons, pad.left_y), (button, lean));
        }
        let generic = parse("Horn = Ctrl\nHandbrake = Shift").unwrap();
        for vk in [0xA0, 0xA1, 0xA2, 0xA3] {
            assert_eq!(press(&generic, vk).left_y, 0.0);
        }
        let numpad = parse("LS = Num2\n").unwrap();
        assert_eq!(press(&numpad, 0x62).buttons, LEFT_STICK);
    }

    #[test]
    fn driving_remaps_gas_brake_lean_handbrake_and_cinematic_auto_drive() {
        let b = stock_bindings();
        let keys = [ks(b'W'), ks(0xA0), ks(0x20)];
        let held = |vk: u8| key_held(&keys, vk);
        let pad = eval_pad(&b, held, &keys, Seat::Driver, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(pad.right_trigger, 1.0);
        assert_eq!(pad.left_trigger, 0.0);
        assert_eq!(pad.left_y, 1.0);
        assert_eq!(pad.buttons, A, "Space sends A handbrake and suppresses X");

        // Driving with Shift alone (A = Shift, Enter) leans forward without pressing A handbrake.
        let lean_only = eval_pad(
            &b,
            |vk| key_held(&[ks(0xA0)], vk),
            &[ks(0xA0)],
            Seat::Driver,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(lean_only.left_y, 1.0);
        assert_eq!(lean_only.buttons, 0, "Shift leans while driving without triggering A handbrake");

        // Normal driving: LMB fires RB, RMB does not brake or press LB.
        let lmb = eval_pad(&b, |vk| vk == 1, &[], Seat::Driver, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(lmb.buttons, RIGHT_SHOULDER);
        assert_eq!(lmb.right_trigger, 0.0);
        let rmb = eval_pad(&b, |vk| vk == 2, &[], Seat::Driver, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(rmb.buttons, 0);
        assert_eq!(rmb.left_trigger, 0.0);

        // Radial wheel suppresses LMB -> RB.
        let wheel = eval_pad(&b, |vk| vk == 1, &[], Seat::Driver, false, true, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(wheel.buttons, 0);

        // Cinematic Camera: Space yields back to X (Auto Drive), LMB/RMB stay RT/LT.
        let cin = eval_pad(
            &b,
            |vk| vk == 0x20 || vk == 1 || vk == 2,
            &[ks(0x20)],
            Seat::Driver,
            true,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(cin.buttons, X);
        assert_eq!((cin.left_trigger, cin.right_trigger), (1.0, 1.0));

        // Hold D-Pad Down (Quick Nav / Camera overlay) in a car yields Space -> X
        // (`CAMERA 1 / 2 / 3 [Space]`) while keeping W accelerating.
        let qnav_keys = [ks(b'W'), ks(40), ks(0x20)];
        let qnav = eval_pad(
            &b,
            |vk| key_held(&qnav_keys, vk),
            &qnav_keys,
            Seat::Driver,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(qnav.right_trigger, 1.0);
        assert_eq!(qnav.buttons, DOWN | X, "Hold Down + Space sends X for CAMERA 1/2/3, not A handbrake");

        // Literal X key in a car always sends Xbox X without triggering Handbrake.
        let lit_x = eval_pad(
            &b,
            |vk| vk == b'X',
            &[ks(b'X')],
            Seat::Driver,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(lit_x.buttons, X);
    }

    #[test]
    fn a_rebind_click_stays_suppressed_when_f10_closes_before_release() {
        let swallowed = AtomicU32::new(0);
        let captured = AtomicU8::new(0);
        for (down, up, param, vk) in [
            (wm::WM_LBUTTONDOWN, wm::WM_LBUTTONUP, 0, 1),
            (wm::WM_RBUTTONDOWN, wm::WM_RBUTTONUP, 0, 2),
            (wm::WM_MBUTTONDOWN, wm::WM_MBUTTONUP, 0, 4),
            (wm::WM_XBUTTONDOWN, wm::WM_XBUTTONUP, 1 << 16, 5),
            (wm::WM_XBUTTONDOWN, wm::WM_XBUTTONUP, 2 << 16, 6),
        ] {
            assert!(rebind_button(down, param, &swallowed, &captured));
            assert_eq!(captured.swap(0, Acquire), vk);
            assert_eq!(swallowed.load(Relaxed), 1 << vk);
            // Up must reach normal release handling, not be re-captured.
            assert!(!rebind_button(up, param, &swallowed, &captured));
            assert_eq!(captured.load(Acquire), 0);
            swallowed.fetch_and(0, Relaxed);
        }
    }

    #[test]
    fn a_click_that_brings_the_window_to_the_front_presses_nothing() {
        // `WM_MOUSEACTIVATE`'s lParam: the hit test, then the mouse message.
        let activate = |hit: u32, mouse: u32| ((mouse as isize) << 16) | hit as isize;
        let client = activate(wm::HTCLIENT, wm::WM_LBUTTONDOWN);
        ACTIVATING.store(0, Relaxed);
        FOCUS_CLICK.store(0, Relaxed);
        // The activating click: its down and its up are not seen.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, client));
        assert_ne!(ignored_buttons() & (1 << 1), 0);
        assert!(focus_click(wm::WM_LBUTTONDOWN, 0, 0));
        assert_eq!(FOCUS_CLICK.load(Relaxed), 1 << 1);
        assert!(focus_click(wm::WM_LBUTTONUP, 0, 0));
        assert_eq!(FOCUS_CLICK.load(Relaxed), 0);
        // The next click, in the window already in front, is a click.
        assert!(!focus_click(wm::WM_LBUTTONDOWN, 0, 0));
        assert!(!focus_click(wm::WM_LBUTTONUP, 0, 0));
        // Mouse5 (XBUTTON2) activating, then the focus lost before its up:
        // nothing stays ignored, and no later click is taken for it.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, activate(wm::HTCLIENT, wm::WM_XBUTTONDOWN)));
        assert!(focus_click(wm::WM_XBUTTONDOWN, 2 << 16, 0));
        assert_eq!(FOCUS_CLICK.load(Relaxed), 1 << 6);
        assert!(!focus_click(wm::WM_KILLFOCUS, 0, 0));
        assert_eq!(FOCUS_CLICK.load(Relaxed), 0);
        assert!(!focus_click(wm::WM_RBUTTONDOWN, 0, 0));
        // A focus lost between the activation and its click: no click is eaten.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, client));
        assert!(!focus_click(wm::WM_KILLFOCUS, 0, 0));
        assert!(!focus_click(wm::WM_LBUTTONDOWN, 0, 0));
        assert!(!focus_click(wm::WM_LBUTTONUP, 0, 0));
        // A framed window activated from its title bar: that click is the
        // frame's (`WM_NCLBUTTONDOWN`), and the first click inside is a click.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, activate(wm::HTCAPTION, wm::WM_NCLBUTTONDOWN)));
        assert!(!focus_click(wm::WM_NCLBUTTONDOWN, 0, 0));
        assert!(!focus_click(wm::WM_LBUTTONDOWN, 0, 0));
        assert!(!focus_click(wm::WM_LBUTTONUP, 0, 0));
        assert_eq!(FOCUS_CLICK.load(Relaxed), 0);
        // Activation with no client button down must not eat the next click.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, activate(wm::HTCLIENT, wm::WM_MOUSEMOVE)));
        assert!(!focus_click(wm::WM_LBUTTONDOWN, 0, 0));
        // Native bindings ignore an activating button too.
        assert!(!focus_click(wm::WM_MOUSEACTIVATE, 0, activate(wm::HTCLIENT, wm::WM_RBUTTONDOWN)));
        assert!(focus_click(wm::WM_RBUTTONDOWN, 0, 0));
        assert_ne!(ignored_buttons() & (1 << 2), 0);
        assert!(focus_click(wm::WM_RBUTTONUP, 0, 0));
        assert_eq!(ignored_buttons() & (1 << 2), 0);
    }

    #[test]
    fn controller_cursor_yields_to_keyboard_menu_and_unlock() {
        assert!(pad_cursor_hidden(false, true, false, false));
        assert!(pad_cursor_hidden(true, false, false, false));
        assert!(!pad_cursor_hidden(true, false, true, false));
        assert!(!pad_cursor_hidden(true, true, false, true));
        assert!(!pad_cursor_hidden(false, false, false, false));
    }

    #[test]
    fn boat_driver_keeps_space_as_x_jump_with_ws_throttle() {
        let b = stock_bindings();
        let keys = [ks(b'W'), ks(0x20)];
        let held = |vk: u8| key_held(&keys, vk);
        let pad = eval_pad(&b, held, &keys, Seat::BoatDriver, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(pad.right_trigger, 1.0);
        assert_eq!(pad.buttons, X, "Boats keep Space as X for boat-to-boat jump");
    }

    fn flight_pad(b: &Bindings, vks: &[u8], seat: Seat, ui: UiMode) -> PadState {
        let keys: Vec<_> = vks.iter().copied().map(ks).collect();
        eval_pad(
            b, |vk| key_held(&keys, vk), &keys, seat, false, false, ui, PadState::default(),
            0, [0.0; 2], GameplayControls::default(),
        )
    }

    #[test]
    fn aircraft_defaults_and_old_files_separate_throttle_pitch_and_gear() {
        for b in [parse(DEFAULT_BINDINGS_INI).unwrap(), stock_bindings()] {
            let fly = |vks| flight_pad(&b, vks, Seat::AircraftPilot, UiMode::None);
            let takeoff = fly(&[b'W', 0xA2]);
            assert_eq!((takeoff.right_trigger, takeoff.left_y, takeoff.buttons), (1.0, -1.0, 0));
            let descent = fly(&[b'S', 0xA1]);
            assert_eq!((descent.left_trigger, descent.left_y, descent.buttons), (1.0, 1.0, 0));
            assert_eq!(fly(b"W").left_y, 0.0);
            assert_eq!(fly(b"D").left_x, 1.0);
            assert_eq!(fly(&[1]).right_trigger, 1.0);
            assert_eq!(fly(&[2]).left_trigger, 1.0);
            assert_eq!(fly(b"G").buttons, LEFT_STICK);
            assert_eq!(fly(&[13]).buttons, A);
            let overlay = fly(&[40, b'W', 0xA0, b'G', b'Q', 0x20]);
            assert_eq!((overlay.right_trigger, overlay.left_y), (1.0, 1.0));
            assert_eq!(overlay.buttons, DOWN | LEFT_STICK | RIGHT_SHOULDER | X);
            let native = b.flight.native(b.native_actions);
            assert_eq!((native.quick_throw, native.dive), (0, 0));
            assert_eq!((b.native_actions.quick_throw, b.native_actions.dive), (b'G', 0x11));
        }
    }

    #[test]
    fn aircraft_follows_rebound_keys_and_only_consumes_active_sides() {
        let b = parse(
            "MoveUp = I, Z\nMoveDown = K\nLookUp = I\nLookDown = K\nA = Shift, Enter\nLS = Ctrl, Num5\n\
             AircraftPitchForward = LShift, Num8\nAircraftPitchBack = Num2\nLandingGear = P\nQuickThrow = P",
        ).unwrap();
        let fly = |vks| flight_pad(&b, vks, Seat::AircraftPilot, UiMode::None);
        let up = fly(&[b'I', 0x62]);
        assert_eq!((up.right_trigger, up.left_y, up.right_y), (1.0, -1.0, 0.0));
        let down = fly(&[b'K', 0x68]);
        assert_eq!((down.left_trigger, down.left_y, down.right_y), (1.0, 1.0, 0.0));
        assert_eq!(fly(b"Z").right_trigger, 1.0);
        assert_eq!(fly(b"W").right_trigger, 0.0);
        assert_eq!(fly(&[0xA0]).buttons, 0);
        assert_eq!(fly(&[0xA1]).buttons, A);
        assert_eq!(fly(&[0xA0, 0xA1]).buttons, A);
        assert_eq!(fly(&[0x65]).buttons, LEFT_STICK);
        assert_eq!(fly(b"P").buttons, LEFT_STICK);
        assert_eq!(fly(b"G").buttons, 0);
        assert_eq!(b.flight.native(b.native_actions).quick_throw, 0);
        let changed = parse("aircraft_gear = P\nMoveUp = Z\nQuickThrow = G").unwrap();
        assert_eq!(changed.flight.native(changed.native_actions).quick_throw, b'G');
        let unbound = parse("AircraftGear = none\nLS = Ctrl\nMoveUp = W").unwrap();
        assert_eq!(unbound.flight.gear, 0);
        assert_eq!(flight_pad(&unbound, &[0xA2], Seat::AircraftPilot, UiMode::None).buttons, LEFT_STICK);
    }

    #[test]
    fn aircraft_invalid_pitch_pairs_keep_stick_and_do_not_steal_keys() {
        for config in [
            "AircraftPitchForward = Num8",
            "AircraftPitchBack = none",
            "AircraftPitchForward = W\nAircraftPitchBack = S",
            "AircraftPitchForward = Q\nAircraftPitchBack = E",
            "AircraftPitchForward = I\nAircraftPitchBack = K",
            "AircraftPitchForward = Shift\nAircraftPitchBack = LShift",
            "AircraftPitchForward = Num8\nAircraftPitchBack = Num8",
            "AircraftPitchForward = Num8\nAircraftPitchBack = G",
            "AircraftPitchForward = Mouse1\nAircraftPitchBack = Mouse2",
            "Y = Shift", "Y = G\nLS = Ctrl",
        ] {
            let b = parse(&format!(
                "MoveUp = W\nMoveDown = S\nLookUp = I\nLookDown = K\nRT = Mouse1\nLT = Mouse2\n{config}"
            )).unwrap();
            let pad = flight_pad(&b, b"W", Seat::AircraftPilot, UiMode::None);
            assert_eq!((pad.right_trigger, pad.left_y), (0.0, 1.0), "{config}");
        }
        let b = parse("Y = G\nLS = Ctrl").unwrap();
        assert_eq!(flight_pad(&b, b"G", Seat::AircraftPilot, UiMode::None).buttons, Y);
        assert_eq!(flight_pad(&b, &[0xA2], Seat::AircraftPilot, UiMode::None).buttons, LEFT_STICK);
    }

    #[test]
    fn aircraft_first_live_edit_preserves_the_other_pitch_direction() {
        let legacy = "MoveUp = W\r\nMoveDown = S\r\n# AircraftPitchBack = P\r\nLandingGear = P\r\n";
        let edited = upsert_ini_key(legacy, "AircraftPitchForward", &[], "Num8");
        let parsed = parse_bindings(&edited, true).unwrap();
        assert_eq!(parsed.flight.pitch, [vec![0x68], vec![0x11]]);
        let cleared = upsert_ini_key(&edited, "AircraftPitchBack", &[], "none");
        let saved = upsert_ini_key(&cleared, "AircraftPitchForward", &[], "LShift");
        assert!(parse_bindings(&saved, true).unwrap().axes[11].is_empty());
        let gear = CONTROLS.iter().find(|m| m.key == "AircraftGear").unwrap();
        let saved = upsert_ini_key(&saved, gear.key, gear.aliases, "G");
        assert!(!saved.contains("LandingGear = P"));
        assert_eq!(parse_bindings(&saved, true).unwrap().flight.gear, b'G');
    }

    #[test]
    fn aircraft_requires_reachable_pitch_and_gear_keys() {
        for key in ["F5", "F6", "F7", "F8", "F9", "F10", "LBracket", "RBracket"] {
            for (fwd, back) in [(key, "Num2"), ("Num8", key)] {
                let b = parse(&format!(
                    "MoveUp = W\nAircraftPitchForward = {fwd}\nAircraftPitchBack = {back}",
                )).unwrap();
                let pad = flight_pad(&b, b"W", Seat::AircraftPilot, UiMode::None);
                assert_eq!((pad.right_trigger, pad.left_y), (0.0, 1.0), "{fwd}, {back}");
            }
            let b = parse(&format!("LS = Ctrl\nAircraftGear = {key}")).unwrap();
            assert_eq!(b.flight.gear, 0, "{key}");
            assert!(b.flight.pitch[0].is_empty(), "{key}");
        }
        let b = parse("AircraftPitchForward = F9, Num8\nAircraftPitchBack = Num2").unwrap();
        assert_eq!(b.flight.pitch, [vec![0x68], vec![0x62]]);
    }

    #[test]
    fn flight_reserves_only_assigned_wheel_directions() {
        for (key, up, down) in [("WheelUp", true, false), ("WheelDown", false, true)] {
            let b = parse(&format!("MoveUp = W\nAircraftGear = {key}")).unwrap();
            let cfg = b.flight.native(b.native_actions);
            assert!(cfg.wheel_weapon_switch);
            assert_eq!((cfg.reserve_wheel_up, cfg.reserve_wheel_down), (up, down));
            assert!(!b.native_actions.reserve_wheel_up && !b.native_actions.reserve_wheel_down);
        }
    }

    #[test]
    fn aircraft_overrides_are_pilot_only() {
        let b = stock_bindings();
        let pilot = Seat::AircraftPilot;
        for seat in [
            Seat::Passenger, Seat::None, control_seat(pilot, false, false, StickContext::Idle),
            control_seat(pilot, true, true, StickContext::Idle),
            control_seat(pilot, true, false, StickContext::Minigame),
        ] {
            let pad = flight_pad(&b, &[b'W', 0xA0, 0xA2, b'G'], seat, UiMode::None);
            assert_eq!((pad.right_trigger, pad.left_y, pad.buttons), (0.0, 1.0, A | LEFT_STICK));
        }
        let menu = flight_pad(&b, b"WG", pilot, UiMode::Menu);
        assert_eq!((menu.right_trigger, menu.left_y, menu.buttons), (0.0, 1.0, 0));
        for seat in [Seat::Driver, Seat::BoatDriver] {
            let car = flight_pad(&b, &[b'W', 0xA2, b'G'], seat, UiMode::None);
            assert_eq!((car.right_trigger, car.left_y, car.buttons), (1.0, -1.0, 0));
        }
    }

    #[test]
    fn pilot_yaw_and_fire_prompts_match_the_keys_during_throttle() {
        use larp_core::pad::PadControl as C;
        let b = parse(DEFAULT_BINDINGS_INI).unwrap();
        let normal = bound_keys_of(&b);
        let key = |control| normal.iter().find(|(c, _)| *c == control).unwrap().1[0];
        assert_eq!(b.flight.caps.foot_label(7), Some(11));
        assert_eq!(b.flight.caps.foot_label(11), Some(7));
        let (yaw, fire) = (key(C::RightShoulder), key(C::X));
        assert_eq!((yaw, fire), (b'Q', 0x20));
        let fly = |vks: &[u8]| flight_pad(&b, vks, Seat::AircraftPilot, UiMode::None);
        for (vk, button) in [(yaw, X), (fire, RIGHT_SHOULDER)] {
            for _ in 0..2 {
                let pad = fly(&[b'W', 0xA2, vk]);
                assert_eq!((pad.buttons, pad.left_y, pad.right_trigger), (button, -1.0, 1.0));
            }
            assert_eq!(fly(b"W").buttons, 0);
            assert_eq!(fly(&[]), PadState::default());
        }
        for text in ["X = J, Space\nRB = Q", "X = Space\nRB = P", "X = Space\nRB = Q\nY = Space"] {
            let custom = parse(text).unwrap();
            assert_eq!(custom.flight.caps, larp_game::prompts::KeyCapLayout::default());
        }
    }

    #[test]
    fn aircraft_pilot_maps_q_e_to_x_b_yaw_and_space_to_shoot_and_focus() {
        let b = stock_bindings();
        let q = eval_pad(&b, |vk| vk == b'Q', &[ks(b'Q')], Seat::AircraftPilot, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(q.buttons, X);
        let e = eval_pad(&b, |vk| vk == b'E', &[ks(b'E')], Seat::AircraftPilot, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(e.buttons, B);
        let right = eval_pad(&b, |vk| vk == 39, &[ks(39)], Seat::AircraftPilot, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(right.buttons, RIGHT);
        let space = eval_pad(&b, |vk| vk == 0x20, &[ks(0x20)], Seat::AircraftPilot, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(space.buttons, RIGHT_SHOULDER);
        let focus = eval_pad(&b, |vk| vk == 0x14, &[ks(0x14)], Seat::None, false, false, UiMode::None, PadState::default(), 0, [0.0; 2], GameplayControls::default());
        assert_eq!(focus.buttons, LEFT_STICK | RIGHT_STICK);

        // Hold D-Pad Down in aircraft yields Space -> X (CAMERA 1/2/3) and Q -> RB (MARKERS).
        let air_qnav = eval_pad(
            &b,
            |vk| vk == 40 || vk == 0x20 || vk == b'Q',
            &[ks(40), ks(0x20), ks(b'Q')],
            Seat::AircraftPilot,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(air_qnav.buttons, DOWN | X | RIGHT_SHOULDER);
    }

    #[test]
    fn controller_prompts_are_independent_of_keyboard_input() {
        for (style, expected) in [
            ("xbox", PromptMode::Xbox),
            ("playstation", PromptMode::PlayStation),
            ("auto", PromptMode::Auto),
            ("keys", PromptMode::Auto),
        ] {
            let b = parse(&format!("Enabled = 0\nPrompts = {style}")).unwrap();
            assert_eq!(controller_prompts(&b), expected);
            assert!(!b.enabled);
        }
    }

    #[test]
    fn vk_name_round_trips_and_default_bindings_and_upsert_work() {
        for vk in [1u8, 2, 4, 5, 6, 8, 9, 13, 16, 17, 18, 0x14, 27, 32, 37, 38, 39, 40, b'A', b'Z', b'0', b'9', 0x60, 0x69, 0x70, 0x7B, 0xA0, 0xA5, 0xDB, 0xDD] {
            let name = vk_name(vk);
            assert_eq!(key(&name), Some(vk), "round-trip failed for {vk:#x} ({name})");
        }
        let parsed = parse(DEFAULT_BINDINGS_INI).expect("DEFAULT_BINDINGS_INI must parse");
        assert!(parsed.vehicle.keyboard_driving);
        assert_eq!(parsed.vehicle.auto_center, AutoCenterMode::Auto);
        assert_eq!(parsed.sprint_mode, SprintMode::TapA);
        assert!(parsed.sprint.is_empty());
        assert_eq!(parsed.focus, vec![0x14, 5]);
        assert_eq!(parsed.aircraft_yaw_left, b'Q');
        assert_eq!(parsed.aircraft_yaw_right, b'E');

        let updated = upsert_ini_key("# keep comment\nYawLeft = Q\nInvertY = 0\n", "AircraftYawLeft", &["YawLeft"], "Z");
        assert!(updated.contains("# keep comment"));
        assert!(updated.contains("AircraftYawLeft = Z"));
        assert!(!updated.contains("YawLeft = Q"));
        let cleared = parse("X = none\nRT = unbound\n").expect("unbound buttons/axes parse");
        assert!(!cleared.buttons.iter().any(|&(_, bit)| bit == X));
        assert!(cleared.axes[1].is_empty());

        use larp_core::pad::PadControl as C;
        let bound = bound_keys_of(&parsed);
        let keys_of = |c: C| bound.iter().find(|(k, _)| *k == c).map(|(_, v)| v.clone()).unwrap_or_default();
        assert_eq!(keys_of(C::A), vec![16, 13], "A prompts show Shift first, then Enter");
        assert_eq!(keys_of(C::X), vec![32, b'X']);
        assert_eq!(keys_of(C::Y), vec![b'F']);
        assert_eq!(keys_of(C::RightTrigger), vec![1]);
        assert_eq!(keys_of(C::LeftTrigger), vec![2]);
        assert_eq!(keys_of(C::LeftStickUp), vec![b'W']);
        assert_eq!(keys_of(C::Right), vec![b'E', 39]);
        assert!(keys_of(C::RightStickUp).is_empty());

        // Legacy v2026.12.05 bindings.ini (Enabled, MouseSensitivity, unknown keys, [section]) parses cleanly.
        let legacy = parse(
            "[Controls]\n\
             Enabled = on\n\
             MouseSensitivity = 0.0020\n\
             InvertY = off\n\
             VehicleAutoCenter = on\n\
             MenuMouse = on\n\
             Prompts = auto\n\
             UnknownLegacyKey = 123\n\
             A = Shift, Enter\n\
             LookUp = I\n",
        )
        .expect("legacy v2026.12.05 bindings.ini parses");
        assert!(legacy.enabled);
        assert_eq!(legacy.aim.sensitivity, Some(0.0020));
        assert_eq!(legacy.vehicle.auto_center, AutoCenterMode::On);
        assert_eq!(legacy.axes[9], vec![b'I']);

        let disabled = parse("Enabled = off\nA = Shift\n").expect("Enabled=off parses");
        assert!(!disabled.enabled);

        // Fallback path resolution checks package root, exe dir, and auto-create target.
        let tmp = std::env::temp_dir().join(format!("larp-mnk-resolve-{}", std::process::id()));
        let bin = tmp.join("bin");
        let lad = tmp.join("lad");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::write(tmp.join("options.ini"), "frame_rate = 60\n").unwrap();
        // No bindings.ini anywhere -> chooses package root beside options.ini to auto-create.
        assert_eq!(
            resolve_bindings_path(None, Some(&bin), Some(&lad)),
            (tmp.join("bindings.ini"), false)
        );
        // Dropping bindings.ini beside bin\larp.exe (old v2026.12.05 habit) is found automatically.
        std::fs::write(bin.join("bindings.ini"), "A = Shift\n").unwrap();
        assert_eq!(
            resolve_bindings_path(None, Some(&bin), Some(&lad)),
            (bin.join("bindings.ini"), true)
        );
        // Package root bindings.ini takes precedence over bin\bindings.ini.
        std::fs::write(tmp.join("bindings.ini"), "A = Shift\n").unwrap();
        assert_eq!(
            resolve_bindings_path(None, Some(&bin), Some(&lad)),
            (tmp.join("bindings.ini"), true)
        );
        // Default bindings include IJKL right-stick minigame fallback without polluting R-stick prompts.
        assert_eq!(parsed.axes[6], vec![b'J']);
        assert_eq!(parsed.axes[7], vec![b'L']);
        assert_eq!(parsed.axes[8], vec![b'K']);
        assert_eq!(parsed.axes[9], vec![b'I']);

        // Positional 360-degree virtual stick holds exact angle steady when mouse stops,
        // clamps radially to the unit circle, and slides smoothly around the perimeter.
        let mut ms = Mouse::default();
        ms.update_positional_stick([200, 0], 0.135);
        assert!((ms.stick[0] - 1.0).abs() < 1e-5 && ms.stick[1].abs() < 1e-5);
        // Zero mouse movement must keep the exact held position (never snap back to 0).
        ms.update_positional_stick([0, 0], 0.135);
        assert!((ms.stick[0] - 1.0).abs() < 1e-5 && ms.stick[1].abs() < 1e-5);
        // Moving diagonally up-left pulls cleanly inside/along the unit circle.
        ms.update_positional_stick([-100, -100], 0.135);
        assert!(ms.stick[0].hypot(ms.stick[1]) <= 1.0 + 1e-5);
        assert!(ms.stick[1] > 0.0);

        // Diagonal WASD left stick normalizes cleanly to unit circle (radius 1.0, not sqrt(2)).
        let diag = eval_pad(
            &parsed,
            |vk| vk == b'W' || vk == b'D',
            &[ks(b'W'), ks(b'D')],
            Seat::None,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert!((diag.left_x.hypot(diag.left_y) - 1.0).abs() < 1e-4);

        // Scripted/cinematic vehicle camera keeps W/S on left_y when Shift/Ctrl are not held.
        let cin_ws = eval_pad(
            &parsed,
            |vk| vk == b'W',
            &[ks(b'W')],
            Seat::Driver,
            true,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(cin_ws.right_trigger, 1.0);
        assert_eq!(cin_ws.left_y, 1.0);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn switch_shoulder_suppresses_x_only_while_aiming_on_foot_and_native_actions_parse() {
        let b = parse(DEFAULT_BINDINGS_INI).expect("default bindings parse");
        assert!(b.native_actions.enabled);
        assert!(b.native_actions.wheel_weapon_switch);
        assert_eq!(b.native_actions.headlights, b'H');
        assert_eq!(b.native_actions.quick_throw, b'G');
        assert_eq!(b.native_actions.switch_shoulder, b'X');
        assert_eq!(b.native_actions.dive, 0x11);
        assert_eq!(b.native_actions.vehicle_aim, 2);

        // Aiming on foot (Mouse2 + X): X is suppressed from Xbox X so only native shoulder swap fires.
        let aim_x = eval_pad(
            &b,
            |vk| vk == 2 || vk == b'X',
            &[ks(b'X')],
            Seat::None,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls { shoulder_bound: true, ..Default::default() },
        );
        assert_eq!(aim_x.left_trigger, 1.0);
        assert_eq!(aim_x.buttons & X, 0, "X must not send Xbox X while aiming on foot");

        // Aiming on foot (Mouse2 + Space): Space still sends Xbox X (combat roll / jump).
        let aim_space = eval_pad(
            &b,
            |vk| vk == 2 || vk == 0x20,
            &[ks(0x20)],
            Seat::None,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(aim_space.buttons & X, X);

        // Walking without aiming (X alone): X still sends Xbox X normally.
        let walk_x = eval_pad(
            &b,
            |vk| vk == b'X',
            &[ks(b'X')],
            Seat::None,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(walk_x.buttons & X, X);

        // When NativeActions = 0, aiming + X keeps Xbox X untouched.
        let off = parse("NativeActions = 0\nWheelWeaponSwitch = 0\nLT = Mouse2\nX = Space, X\n")
            .expect("native actions off parses");
        assert!(!off.native_actions.enabled);
        assert!(!off.native_actions.wheel_weapon_switch);
        let off_aim_x = eval_pad(
            &off,
            |vk| vk == 2 || vk == b'X',
            &[ks(b'X')],
            Seat::None,
            false,
            false,
            UiMode::None,
            PadState::default(),
            0,
            [0.0; 2],
            GameplayControls::default(),
        );
        assert_eq!(off_aim_x.buttons & X, X);
    }
}
