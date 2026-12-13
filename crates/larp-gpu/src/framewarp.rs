//! Experimental NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature ID 15).
//!
//! The look latch and pad polls publish coherent watermarks. At presentation,
//! estimate only the motion newer than the rendered view, with a radial angle
//! budget and an orbit inferred from recent camera positions. Keep UI unwarped.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::dlssfg::View;
use crate::host::Host;

/// NVIDIA NGX Feature ID 15 (`NVSDK_NGX_Feature_Reserved15` = Reflex 2 Latewarp).
const NGX_FEATURE_LATEWARP: i32 = 15;

/// Selection mode (`settings.ini` `frame_warp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    /// Disabled (default): zero overhead.
    Off = 0,
    /// Enabled: NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature 15).
    On = 1,
}

impl Mode {
    pub fn from_u8(v: u8) -> Self {
        if v == 0 { Self::Off } else { Self::On }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "disabled" | "default" => Some(Self::Off),
            "1" | "on" | "true" | "yes" | "enabled" | "auto" | "nvidia" | "reflex2" | "reflex 2"
            | "latewarp" | "ngx" => Some(Self::On),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::On => "Reflex 2",
        }
    }
}

/// Active mode (`Off` by default unless `LARP_FRAME_WARP` overrides at launch).
static MODE: AtomicU8 = AtomicU8::new(Mode::Off as u8);
static ENV_INIT: OnceLock<()> = OnceLock::new();

/// Tunables (initialized once from `LARP_FRAME_WARP_*`, live-updatable).
/// On unless `LARP_FRAME_WARP_WITH_FG` says otherwise: a launcher that never receives the
/// variable would leave the warp unrecorded under frame generation, and the status at
/// "calibrating camera..." for good.
static WITH_FG: AtomicBool = AtomicBool::new(true);
/// Default 1.9 deg keeps `nvngx_latewarp.dll` on its clean single-pass gather kernel (<2.0 deg).
static MAX_DEG_BITS: AtomicU32 = AtomicU32::new(1.9f32.to_bits());
static INPUT_DELAY_MS_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// How much of the inferred orbit the warp follows (`LARP_FRAME_WARP_ORBIT`, 0 to 1; 0 unless set).
/// At 1 the eye is moved around the pivot as it turns, which uncovers a strip beside every near
/// thing (the character first of all) that the runtime has no picture for: it leaves the old
/// pixels there behind a dotted fade. At 0 the warp only turns: no pixel depends on its depth,
/// nothing is uncovered inside the picture, and the character leans with the turn by at most
/// the warp's angle until the next frame of the title's.
static ORBIT_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// How much of the up and down turn foretold from the stick the warp makes
/// (`LARP_FRAME_WARP_PITCH`, 0 to 1; 0 unless set; the mouse's is made whole). A stick pushed sideways is rarely level, and a
/// third-person camera that levels itself does not follow what is left of it: the warp then
/// pushes the picture up or down by a turn the title never makes, and a band at the top or the
/// bottom of the screen has no picture. The up and down turn of a newer view of the title's own
/// is not what this scales.
static PITCH_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// Draw ahead (`LARP_FRAME_WARP_AHEAD`, 0 to 2; 0.7 unless set, 0 is off): the title draws each frame
/// with its camera already turned by this part of the turn foretold for the time until the
/// frame's warp, so the warp has less to make up and uncovers a narrower strip. It is the
/// title's shared camera that is turned, the one everything that draws reads; the camera's own
/// state, which the next frame's camera comes from, is not ([`draw_ahead`]).
static AHEAD_BITS: AtomicU32 = AtomicU32::new(0.7f32.to_bits());

/// Sets draw ahead from the settings (`frame_warp_ahead`): a part from 0 (off) to 2, or `None`
/// for the build's own 0.7. `LARP_FRAME_WARP_AHEAD` wins over the file: the settings give its
/// value here in the file's place.
pub fn set_ahead(part: Option<f32>) {
    let part = part.filter(|p| p.is_finite()).unwrap_or(0.7).clamp(0.0, 2.0);
    AHEAD_BITS.store(part.to_bits(), Ordering::Relaxed);
}

/// `frame_warp_reach` in settings.ini and F10: the most the warp turns a frame (degrees, before
/// the camera's and the frame rate's shares). 1.9 unless set.
pub fn set_reach(degrees: Option<f32>) {
    let degrees = degrees.filter(|d| d.is_finite()).unwrap_or(1.9).clamp(0.5, 15.0);
    MAX_DEG_BITS.store(degrees.to_bits(), Ordering::Relaxed);
}

/// The most a frame is drawn ahead by, in warp limits (`LARP_FRAME_WARP_AHEAD_REACH`, 0 to 4;
/// 1 unless set). Up to 1 the warp can always take the whole of it back when the input stops
/// between the camera's turn and the warp, so the picture never runs past the input; above 1
/// it can run past by the rest for a frame.
static AHEAD_REACH_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
/// How much of the inferred orbit a frame drawn ahead follows (`LARP_FRAME_WARP_AHEAD_ORBIT`,
/// 0 to 1; 1 unless set). Unlike the warp's, this is a drawn picture: nothing is uncovered.
static AHEAD_ORBIT_BITS: AtomicU32 = AtomicU32::new(1.0f32.to_bits());

/// Lock states:
/// - `BLOCK_LOCKED`: set by `mouselook` when `LookInputBlock` locks camera look (cutscenes/minigames).
/// - `MENU_LOCKED`: set by `gameinput` while F10 settings menu or startup pipeline hold is active.
static BLOCK_LOCKED: AtomicBool = AtomicBool::new(false);
static MENU_LOCKED: AtomicBool = AtomicBool::new(false);
static FIRST_PERSON: AtomicBool = AtomicBool::new(false);
static VEHICLE: AtomicBool = AtomicBool::new(false);
static TRACE: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU64 = AtomicU64::new(1);

pub fn set_vehicle(on: bool) {
    VEHICLE.store(on, Ordering::Relaxed);
}

#[inline]
fn look_locked() -> bool {
    BLOCK_LOCKED.load(Ordering::Acquire) || MENU_LOCKED.load(Ordering::Acquire)
}

/// Live telemetry counters (lock-free reads for expanded F9 overlay & F10 status).
static LAST_GPU_US: AtomicU32 = AtomicU32::new(0);
static LAST_AGE_MS_X10: AtomicU32 = AtomicU32::new(0);
static LAST_WARP_DEG_X100: AtomicU32 = AtomicU32::new(0);
/// `0` = idle/armed, `1` = NVIDIA Reflex 2 (NGX) active.
static ACTIVE_BACKEND: AtomicU8 = AtomicU8::new(0);
static TRUSTED_NOW: AtomicBool = AtomicBool::new(false);
static WARPED_FRAMES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_FRAMES: AtomicU64 = AtomicU64::new(0);

/// Initializes optional tuning overrides from `LARP_FRAME_WARP*` environment variables once.
pub fn init_from_env() {
    ENV_INIT.get_or_init(|| {
        TRACE.store(std::env::var("LARP_FRAME_WARP_TRACE").as_deref() == Ok("1"), Ordering::Relaxed);
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_WITH_FG") {
            let on = matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes");
            WITH_FG.store(on, Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_MAX_DEG")
            && let Ok(deg) = v.trim().parse::<f32>()
            && deg.is_finite()
        {
            MAX_DEG_BITS.store(deg.clamp(0.5, 15.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_INPUT_DELAY_MS")
            && let Ok(ms) = v.trim().parse::<f32>()
            && ms.is_finite()
        {
            INPUT_DELAY_MS_BITS.store(ms.clamp(0.0, 50.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_ORBIT")
            && let Ok(part) = v.trim().parse::<f32>()
            && part.is_finite()
        {
            let part = part.clamp(0.0, 1.0);
            ORBIT_BITS.store(part.to_bits(), Ordering::Relaxed);
            tracing::info!(part, "frame warp: the part of the orbit the warp follows (LARP_FRAME_WARP_ORBIT)");
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_PITCH")
            && let Ok(part) = v.trim().parse::<f32>()
            && part.is_finite()
        {
            let part = part.clamp(0.0, 1.0);
            PITCH_BITS.store(part.to_bits(), Ordering::Relaxed);
            tracing::info!(part, "frame warp: the part of the stick's foretold up and down turn the warp makes (LARP_FRAME_WARP_PITCH)");
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_AHEAD")
            && let Ok(part) = v.trim().parse::<f32>()
            && part.is_finite()
        {
            AHEAD_BITS.store(part.clamp(0.0, 2.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_AHEAD_ORBIT")
            && let Ok(part) = v.trim().parse::<f32>()
            && part.is_finite()
        {
            AHEAD_ORBIT_BITS.store(part.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
        }
        if let Ok(v) = std::env::var("LARP_FRAME_WARP_AHEAD_REACH")
            && let Ok(reach) = v.trim().parse::<f32>()
            && reach.is_finite()
        {
            AHEAD_REACH_BITS.store(reach.clamp(0.0, 4.0).to_bits(), Ordering::Relaxed);
        }
        tracing::info!(
            with_fg = WITH_FG.load(Ordering::Relaxed),
            orbit = f32::from_bits(ORBIT_BITS.load(Ordering::Relaxed)),
            pitch = f32::from_bits(PITCH_BITS.load(Ordering::Relaxed)),
            ahead = f32::from_bits(AHEAD_BITS.load(Ordering::Relaxed)),
            ahead_orbit = f32::from_bits(AHEAD_ORBIT_BITS.load(Ordering::Relaxed)),
            ahead_reach = f32::from_bits(AHEAD_REACH_BITS.load(Ordering::Relaxed)),
            "frame warp: settings in use"
        );
    });
}

/// Selected only by the manual frame_warp entry in settings.ini.
pub fn set_mode(mode: Mode) {
    init_from_env();
    let prev = MODE.swap(mode as u8, Ordering::AcqRel);
    if prev != mode as u8 {
        GENERATION.fetch_add(1, Ordering::AcqRel);
        tracing::info!(mode = mode.label(), "frame warp: mode changed");
        if mode == Mode::Off {
            ACTIVE_BACKEND.store(0, Ordering::Relaxed);
            TRUSTED_NOW.store(false, Ordering::Relaxed);
        }
    }
}

/// Current Frame Warp mode.
#[inline]
pub fn mode() -> Mode {
    init_from_env();
    Mode::from_u8(MODE.load(Ordering::Relaxed))
}

/// Fast-path check: true when Reflex 2 Frame Warp is enabled.
#[inline]
pub fn active() -> bool {
    MODE.load(Ordering::Relaxed) != Mode::Off as u8
}

/// Whether `dlssfg::dispatched` should capture depth + camera inputs for Frame Warp.
#[inline]
pub(crate) fn wants_inputs() -> bool {
    active()
}

/// Whether Frame Warp should also warp the HUDless frame when DLSS FG / MFG is on.
#[inline]
pub(crate) fn with_fg_active() -> bool {
    active() && WITH_FG.load(Ordering::Relaxed)
}

/// Snapshot of live Reflex 2 Frame Warp metrics for the expanded F9 overlay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OverlayStats {
    /// `0` = armed/idle, `1` = NVIDIA Reflex 2 (NGX).
    pub(crate) backend: u8,
    pub(crate) missing_dll: bool,
    pub(crate) trusted: bool,
    pub(crate) gpu_us: u64,
    pub(crate) age_ms: f32,
    pub(crate) warp_deg: f32,
    pub(crate) warped_frames: u64,
}

/// Lock-free live snapshot for the expanded overlay (`None` when Frame Warp is Off).
#[inline]
pub(crate) fn overlay_stats() -> Option<OverlayStats> {
    if !active() {
        return None;
    }
    let backend = ACTIVE_BACKEND.load(Ordering::Relaxed);
    let missing_dll = backend == 0 && latewarp_dll_path().is_none();
    Some(OverlayStats {
        backend,
        missing_dll,
        trusted: TRUSTED_NOW.load(Ordering::Relaxed),
        gpu_us: u64::from(LAST_GPU_US.load(Ordering::Relaxed)),
        age_ms: LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0,
        warp_deg: LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0,
        warped_frames: WARPED_FRAMES.load(Ordering::Relaxed),
    })
}

/// Live status string for the in-game F10 menu.
pub fn status() -> String {
    if !active() {
        return String::new();
    }
    if ACTIVE_BACKEND.load(Ordering::Relaxed) == 0 && latewarp_dll_path().is_none() {
        return "nvngx_latewarp.dll not found (place in dlss/ or streamline/)".to_owned();
    }
    if !TRUSTED_NOW.load(Ordering::Relaxed) {
        return "NVIDIA Reflex 2 (calibrating camera...)".to_owned();
    }
    let gpu_us = LAST_GPU_US.load(Ordering::Relaxed);
    let age = LAST_AGE_MS_X10.load(Ordering::Relaxed) as f32 / 10.0;
    let deg = LAST_WARP_DEG_X100.load(Ordering::Relaxed) as f32 / 100.0;
    if gpu_us > 0 {
        format!("NVIDIA Reflex 2 (NGX) | {gpu_us} us GPU | input age {age:.1} ms | {deg:.2} deg")
    } else {
        "NVIDIA Reflex 2 (NGX)".to_owned()
    }
}

// ============================================================================
// 1. Live Raw Mouse + Controller Input Tracker & Online Camera Calibration
// ============================================================================

/// Fixed-point scale for integrated controller stick units (`sx * dt`, 1e-6 precision).
const STICK_SCALE: f64 = 1_000_000.0;

/// Monotonic cumulative shaped right-stick integral (`sx * dt`, `sy * dt` * `STICK_SCALE`).
static LIVE_STICK_X: AtomicI64 = AtomicI64::new(0);
static LIVE_STICK_Y: AtomicI64 = AtomicI64::new(0);

static EPOCH: OnceLock<Instant> = OnceLock::new();

#[inline]
fn now_ns() -> u64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Snapshot of consumed raw mouse + stick totals captured right beside a frame's
/// camera in `dlssfg::dispatched()`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConsumedInput {
    mouse_ts: u64,
    stick_ts: u64,
    scale: [f64; 2],
    generation: u64,
    first: bool,
    vehicle: bool,
    frame_ns: u64,
    pub(crate) mouse_x: i64,
    pub(crate) mouse_y: i64,
    pub(crate) stick_x: i64,
    pub(crate) stick_y: i64,
}

/// Snapshot both axes and both devices under one lock at viewport capture.
pub(crate) fn snapshot_consumed() -> ConsumedInput {
    if !active() {
        return ConsumedInput::default();
    }
    let tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    ConsumedInput {
        generation: GENERATION.load(Ordering::Acquire),
        first: FIRST_PERSON.load(Ordering::Relaxed),
        vehicle: VEHICLE.load(Ordering::Relaxed),
        frame_ns: now_ns(),
        ..tracker.consumed
    }
}

/// Called from `larp-hle::mouselook`'s dedicated raw-input thread on every `WM_INPUT`
/// mouse motion event while the mouse is captured and look is unlocked.
#[inline]
pub fn record_mouse_counts(dx: i32, dy: i32) {
    if !active() || (dx == 0 && dy == 0) || look_locked() {
        return;
    }
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (x, y) = tracker.live_mouse;
    tracker.push_mouse(now_ns(), x + i64::from(dx), y + i64::from(dy));
}

pub fn mark_input_consumed(scale: [f32; 2]) {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        tracker.consumed.scale = scale.map(f64::from);
        tracker.consume_mouse(now_ns());
    }
}

pub fn discard_mouse() {
    if active() {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        if tracker.live_mouse != (tracker.consumed.mouse_x, tracker.consumed.mouse_y) {
            tracker.consume_mouse(now_ns());
            GENERATION.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Called from `larp-hle::mouselook` when `LookInputBlock` locks or unlocks camera look.
#[inline]
pub fn set_look_locked(locked: bool) {
    if BLOCK_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::modules::gameinput` while F10 settings menu or startup hold is active.
#[inline]
pub fn set_menu_locked(locked: bool) {
    if MENU_LOCKED.swap(locked, Ordering::AcqRel) != locked {
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Called from `larp-hle::firstperson` when switching between 1st-person and 3rd-person.
#[inline]
pub fn set_first_person(on: bool) {
    FIRST_PERSON.store(on, Ordering::Relaxed);
}

/// Called from `larp-hle::modules::gameinput` whenever a real controller state
/// is polled (`rx`, `ry` in `-1.0..=1.0`, up positive).
pub fn record_stick(rx: f32, ry: f32) {
    if !active() || look_locked() {
        return;
    }
    let ts = now_ns();
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let (sx, sy) = tracker.integrate_stick(ts, rx, ry);
    tracker.consumed.stick_x = sx;
    tracker.consumed.stick_y = sy;
    tracker.consumed.stick_ts = ts;
}

/// Radial deadzone + gentle quadratic curve for analog stick input.
fn stick_curve(rx: f32, ry: f32) -> (f64, f64) {
    const DEADZONE: f64 = 0.12;
    let x = f64::from(rx);
    let y = f64::from(ry);
    let mag = (x * x + y * y).sqrt();
    if mag <= DEADZONE || !mag.is_finite() {
        return (0.0, 0.0);
    }
    let norm = ((mag - DEADZONE) / (1.0 - DEADZONE)).min(1.0);
    let shaped = norm * (0.45 + 0.55 * norm);
    let scale = shaped / mag;
    (x * scale, y * scale)
}

/// Median-window online axis calibrator with trust gate (ported from
/// `chasmlol/reflex2-framewarp-reshade`).
const CAL_WINDOW: usize = 15;
const CAL_MIN_SAMPLES: usize = 8;
const TRUST_MOST: i32 = 24;
const TRUST_ON: i32 = 10;
const TRUST_CUT: i32 = 3;

#[derive(Clone, Debug)]
pub(crate) struct AxisCalibrator {
    /// Learned radians per input unit (signed: automatically captures axis sign & Y-invert).
    per_unit: f64,
    known: bool,
    window: [f64; CAL_WINDOW],
    count: usize,
    next: usize,
    trust: i32,
    /// The weight its scale is used at (0 to 1): what the trust gives, eased, so that trust won
    /// and lost a frame at a time does not shake what is foretold.
    eased: f64,
    min_delta: f64,
    max_delta: f64,
    min_abs_per_unit: f64,
}

impl AxisCalibrator {
    fn new(min_delta: f64, max_delta: f64, min_abs_per_unit: f64) -> Self {
        Self {
            per_unit: 0.0,
            known: false,
            window: [0.0; CAL_WINDOW],
            count: 0,
            next: 0,
            trust: 0,
            eased: 0.0,
            min_delta,
            max_delta,
            min_abs_per_unit,
        }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn is_trusted(&self) -> bool {
        self.known && self.trust >= TRUST_ON
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn per_unit(&self) -> f64 {
        if self.is_trusted() { self.per_unit } else { 0.0 }
    }

    fn reset(&mut self) {
        *self = Self::new(self.min_delta, self.max_delta, self.min_abs_per_unit);
    }

    fn observe_mouse(&mut self, delta: f64, angle: f64, scale: f64, old: f64) {
        if (delta != 0.0 || self.known) && scale.is_finite() && scale.abs() >= self.min_abs_per_unit
            && (!self.known || (scale - old).abs() > 0.04 * old.abs())
        {
            self.reset();
            self.per_unit = scale;
            self.known = true;
            self.trust = 5;
        }
        self.measure(delta, angle);
    }

    fn weighted_scale(&self) -> f64 {
        if !self.known { return 0.0; }
        self.per_unit * self.eased
    }

    /// Updates calibration from one observed frame transition (`delta` input units
    /// produced `angle` radians of camera rotation).
    pub(crate) fn measure(&mut self, delta: f64, angle: f64) {
        self.judge(delta, angle);
        let weight = (self.trust as f64 / TRUST_ON as f64).clamp(0.0, 1.0);
        let weight = weight * weight * (3.0 - 2.0 * weight);
        self.eased += (weight - self.eased) * if weight < self.eased { 0.5 } else { 0.35 };
    }

    fn judge(&mut self, delta: f64, angle: f64) {
        if delta.abs() < 1e-9 {
            // Camera turned on its own (cutscene, auto-center, vehicle, smoothing tail).
            if angle.abs() > 0.01 {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
            return;
        }
        if self.known {
            let told = self.per_unit * delta;
            let off = (angle - told).abs();
            // Tolerance: up to 1.5 units + 20% of predicted turn (allows minor frame jitter
            // while rejecting wrong sensitivity, ADS zoom changes, or heavy 3P lag).
            let tol = (1.5 * self.per_unit.abs()).min(0.0025) + 0.20 * told.abs();
            if off <= tol {
                self.trust = (self.trust + 1).min(TRUST_MOST);
            } else {
                self.trust = (self.trust - TRUST_CUT).max(0);
            }
        }
        if delta.abs() < self.min_delta || delta.abs() > self.max_delta {
            return;
        }
        self.window[self.next] = angle / delta;
        self.next = (self.next + 1) % CAL_WINDOW;
        self.count = (self.count + 1).min(CAL_WINDOW);
        if self.count < CAL_MIN_SAMPLES {
            return;
        }
        let mut sorted = [0.0f64; CAL_WINDOW];
        sorted[..self.count].copy_from_slice(&self.window[..self.count]);
        sorted[..self.count].sort_by(f64::total_cmp);
        let middle = sorted[self.count / 2];
        let agree = sorted[..self.count]
            .iter()
            .filter(|&&v| (v - middle).abs() <= 0.15 * middle.abs())
            .count();
        if middle.abs() >= self.min_abs_per_unit && agree * 10 >= self.count * 6 {
            // A smoothed camera can lag input by several frames. Do not let
            // that transient reverse a known mouse axis or amplify it wildly.
            if self.known && self.min_delta >= 1.0 && !(0.15..=3.0).contains(&(middle / self.per_unit)) {
                return;
            }
            self.per_unit = middle;
            self.known = true;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MouseSample {
    ts_ns: u64,
    x: i64,
    y: i64,
}

struct PoseTracker {
    consumed: ConsumedInput,
    live_mouse: (i64, i64),
    correction: [f64; 2],
    orbit: Orbit,
    latest: Option<(View, ConsumedInput)>,
    budget: f64,
    mouse_history: VecDeque<MouseSample>,
    stick_last_ts_ns: u64,
    stick_rx: f32,
    stick_ry: f32,
    /// Online calibrators for raw mouse counts (yaw from dx, pitch from dy).
    mouse_yaw: AxisCalibrator,
    mouse_pitch: AxisCalibrator,
    /// The title's own camera's turn a second (radians, right and up), smoothed the more the
    /// slower it turns, and when it was last measured. The stick's turn is foretold from it: the
    /// title eases and speeds up its stick camera in ways no fixed scale of the stick follows.
    cam_rate: [f64; 2],
    cam_rate_ns: u64,
    /// The time between frames, smoothed (seconds, 0 before the first).
    frame_s: f64,
    /// The stick's shaped deflection over the last frame, its mean (right and up).
    stick_mean: [f64; 2],
    /// Previous real rendered camera & its consumed input snapshot.
    prev_view: Option<View>,
    prev_consumed: Option<ConsumedInput>,
    /// The cameras handed to the title's renderer turned ahead, the newest last.
    ahead: VecDeque<Ahead>,
    /// Seconds from a camera's hand-over to the warp of its frame, smoothed.
    ahead_lead: f64,
    /// The most the warp may turn a frame now (radians), as [`PoseTracker::predict`] last had it:
    /// what a frame is drawn ahead by is held to a multiple of it (`AHEAD_REACH_BITS`).
    limit: f64,
    /// The last turn drawn ahead: each one eases from it, so that a rough reading of the
    /// input's speed does not shake the picture. With it, when it was made and the title's own
    /// forward axis then.
    ahead_turn: [f64; 2],
    ahead_last: Option<(u64, [f64; 3])>,
    /// With draw ahead on: how far the picture shown leads the title's own camera (what the
    /// frame was drawn ahead by plus the warp's turn), which is what is kept even; and the time
    /// from a frame's input to its warp, smoothed (seconds, 0 before the first).
    lead: [f64; 2],
    span: f64,
    /// Frames whose camera was found among `ahead`, found by its turn alone, and not found,
    /// since the last trace line; and how far the nearest was at the last miss (its back axis,
    /// its position in metres).
    ahead_found: [u32; 3],
    ahead_nearest: [f64; 2],
}

/// A camera drawn ahead: what the title's renderer was given, and what the title's own was.
#[derive(Clone, Copy)]
struct Ahead {
    ts_ns: u64,
    /// As drawn: the back axis and the position in the world, by which the frame's view is found.
    back: [f32; 3],
    at: [f64; 3],
    /// The title's own camera: its axes right, up and back, and how far the drawn one's
    /// position is from its.
    own: [[f64; 3]; 3],
    shift: [f64; 3],
    /// The turn it was drawn ahead by (radians, right and up).
    turn: [f64; 2],
}

impl PoseTracker {
    fn new() -> Self {
        Self {
            consumed: ConsumedInput::default(),
            live_mouse: (0, 0),
            correction: [0.0; 2],
            orbit: Orbit::default(),
            latest: None,
            budget: 0.7,
            mouse_history: VecDeque::with_capacity(512),
            stick_last_ts_ns: 0,
            stick_rx: 0.0,
            stick_ry: 0.0,
            mouse_yaw: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            mouse_pitch: AxisCalibrator::new(6.0, 4000.0, 2e-5),
            cam_rate: [0.0; 2],
            cam_rate_ns: 0,
            frame_s: 0.0,
            stick_mean: [0.0; 2],
            prev_view: None,
            prev_consumed: None,
            ahead: VecDeque::with_capacity(AHEAD_KEPT),
            ahead_lead: 0.03,
            limit: 0.0,
            ahead_turn: [0.0; 2],
            ahead_last: None,
            lead: [0.0; 2],
            span: 0.0,
            ahead_found: [0; 3],
            ahead_nearest: [0.0; 2],
        }
    }

    /// The turn a second (radians, right and up) the title's camera is making from the mouse
    /// or the stick as they are now. Zero while nothing is known of it.
    fn turn_rate(&self, now: u64) -> [f64; 2] {
        match self.mouse_rate(now) {
            Some(rate) => {
                let part = slow_fade(rate[0].hypot(rate[1]));
                rate.map(|r| r * part)
            }
            None => self.stick_rate(now),
        }
    }

    /// The mouse's turn a second by its last reports: over as many of them as make sixteen
    /// counts, back to 150 ms, so that a slow pan (a count every few milliseconds) reads as
    /// evenly as a fast one. `None` once its reports have stopped.
    fn mouse_rate(&self, now: u64) -> Option<[f64; 2]> {
        let last = self.mouse_history.back()?;
        let gap = now.saturating_sub(last.ts_ns);
        if gap >= 80_000_000 {
            return None;
        }
        let mut first = last;
        let mut reports = 0u64;
        for s in self.mouse_history.iter().rev().skip(1) {
            let span = last.ts_ns.saturating_sub(s.ts_ns);
            if span > 150_000_000 {
                break;
            }
            first = s;
            reports += 1;
            let travel = ((last.x - s.x) as f64).hypot((last.y - s.y) as f64);
            if travel >= 16.0 && span >= 8_000_000 {
                break;
            }
        }
        let span = last.ts_ns.saturating_sub(first.ts_ns);
        if reports == 0 || span < 8_000_000 {
            return None;
        }
        // Stopped: nothing for three of the times between its reports.
        if gap > (3 * span / reports).max(12_000_000) {
            return None;
        }
        let counts = [(last.x - first.x) as f64, (last.y - first.y) as f64];
        if counts == [0.0; 2] {
            return None;
        }
        let seconds = span.max(now.saturating_sub(first.ts_ns).saturating_sub(2_000_000)) as f64 * 1e-9;
        Some([self.mouse_yaw.weighted_scale() * counts[0] / seconds,
              self.mouse_pitch.weighted_scale() * counts[1] / seconds])
    }

    /// The stick's turn a second: the title's own camera's, as it was last seen to turn, by how
    /// the stick is held now against how it was held over that frame (an axis let go or pushed
    /// the other way foretells nothing; one pushed further, a little more).
    fn stick_rate(&self, now: u64) -> [f64; 2] {
        if self.stick_last_ts_ns == 0 || now.saturating_sub(self.stick_last_ts_ns) >= 50_000_000
            || self.cam_rate_ns == 0 || now.saturating_sub(self.cam_rate_ns) >= 150_000_000
        {
            return [0.0; 2];
        }
        let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
        let held = |now: f64, mean: f64| {
            if mean.abs() < 0.02 || now * mean <= 0.0 { 0.0 } else { (now / mean).min(1.25) }
        };
        let pitch = f32::from_bits(PITCH_BITS.load(Ordering::Relaxed)) as f64;
        let rate = [self.cam_rate[0] * held(sx, self.stick_mean[0]),
                    self.cam_rate[1] * held(sy, self.stick_mean[1]) * pitch];
        let part = slow_fade(rate[0].hypot(rate[1]));
        rate.map(|r| r * part)
    }

    /// The title's own camera for a frame's view, and the turn the frame was drawn ahead by:
    /// the view itself and no turn if it was not. `now` (the warp's time) also measures the
    /// time from the camera's turn to the warp.
    fn own_view(&mut self, view: &View, now: Option<u64>) -> (View, [f64; 2]) {
        if self.ahead.is_empty() {
            return (*view, [0.0; 2]);
        }
        let back: [f32; 3] = std::array::from_fn(|i| view.to_world[2][i] as f32);
        let at = axis(view, 3);
        // By its turn and its place; failing that by its turn alone, if that is exact (the
        // newest such).
        let (mut exact, mut loose): (Option<(f64, Ahead)>, Option<(f64, Ahead)>) = (None, None);
        // How many are as near as the nearest: a camera at rest is found among several.
        let mut alike = 0u32;
        let mut nearest = [f64::MAX; 2];
        for a in self.ahead.iter().rev() {
            let turned = (0..3).map(|i| f64::from(a.back[i] - back[i]).powi(2)).sum::<f64>().sqrt();
            let moved = (0..3).map(|i| (a.at[i] - at[i]).powi(2)).sum::<f64>().sqrt();
            if turned < nearest[0] || (turned == nearest[0] && moved < nearest[1]) {
                nearest = [turned, moved];
            }
            if turned < 2e-3 && moved < 0.02 {
                match exact {
                    Some((least, _)) if turned + moved > least + 1e-7 => {}
                    Some((least, _)) if turned + moved >= least - 1e-7 => alike += 1,
                    _ => {
                        exact = Some((turned + moved, *a));
                        alike = 1;
                    }
                }
            }
            if turned < 1e-6 && loose.is_none_or(|(least, _)| turned < least) {
                loose = Some((turned, *a));
            }
        }
        let Some((_, a)) = exact.or(loose) else {
            if now.is_some() {
                self.ahead_found[2] += 1;
                self.ahead_nearest = nearest;
            }
            return (*view, [0.0; 2]);
        };
        if let Some(now) = now {
            self.ahead_found[usize::from(exact.is_none())] += 1;
            if exact.is_some() && alike == 1 {
                let lead = (now.saturating_sub(a.ts_ns) as f64 * 1e-9).clamp(0.004, 0.12);
                self.ahead_lead += (lead - self.ahead_lead) * 0.08;
            }
        }
        let [right, up, back] = a.own;
        let at: [f64; 3] = std::array::from_fn(|i| at[i] - a.shift[i]);
        let own = View {
            to_world: [
                [right[0], right[1], right[2], 0.0],
                [up[0], up[1], up[2], 0.0],
                [back[0], back[1], back[2], 0.0],
                [at[0], at[1], at[2], 1.0],
            ],
            from_world: [
                [right[0], up[0], back[0], 0.0],
                [right[1], up[1], back[1], 0.0],
                [right[2], up[2], back[2], 0.0],
                [-dot3(at, right), -dot3(at, up), -dot3(at, back), 1.0],
            ],
            ..*view
        };
        (own, a.turn)
    }

    fn consume_mouse(&mut self, ts: u64) {
        (self.consumed.mouse_x, self.consumed.mouse_y) = self.live_mouse;
        self.consumed.mouse_ts = ts;
    }

    fn push_mouse(&mut self, ts_ns: u64, x: i64, y: i64) {
        self.live_mouse = (x, y);
        if self.mouse_history.len() >= 512 {
            self.mouse_history.pop_front();
        }
        self.mouse_history.push_back(MouseSample { ts_ns, x, y });
    }

    fn live_mouse_at(&self, target: u64, base: ConsumedInput) -> (i64, i64) {
        self.mouse_history.iter().rev()
            .find(|s| s.ts_ns <= target && s.ts_ns > base.mouse_ts)
            .map_or((base.mouse_x, base.mouse_y), |s| (s.x, s.y))
    }

    fn integrate_stick(&mut self, ts_ns: u64, rx: f32, ry: f32) -> (i64, i64) {
        let prev_ts = self.stick_last_ts_ns;
        self.stick_last_ts_ns = ts_ns;
        let prev_rx = self.stick_rx;
        let prev_ry = self.stick_ry;
        self.stick_rx = rx;
        self.stick_ry = ry;
        if prev_ts == 0 || ts_ns <= prev_ts {
            return (
                LIVE_STICK_X.load(Ordering::Acquire),
                LIVE_STICK_Y.load(Ordering::Acquire),
            );
        }
        let dt = ((ts_ns - prev_ts) as f64 * 1e-9).min(0.05);
        let (sx, sy) = stick_curve(prev_rx, prev_ry);
        let dx = (sx * dt * STICK_SCALE).round() as i64;
        let dy = (sy * dt * STICK_SCALE).round() as i64;
        let nx = if dx != 0 {
            LIVE_STICK_X.fetch_add(dx, Ordering::AcqRel) + dx
        } else {
            LIVE_STICK_X.load(Ordering::Acquire)
        };
        let ny = if dy != 0 {
            LIVE_STICK_Y.fetch_add(dy, Ordering::AcqRel) + dy
        } else {
            LIVE_STICK_Y.load(Ordering::Acquire)
        };
        (nx, ny)
    }

    /// `view` is the title's own camera of the frame; `ahead` the turn the frame was drawn
    /// ahead of it by, which the warp no longer has to make.
    fn predict(&mut self, view: &View, c: ConsumedInput, now: u64, delay: u64, reset: bool, ahead: [f64; 2]) -> Prediction {
        let prev = self.prev_view.zip(self.prev_consumed);
        self.prev_view = Some(*view);
        self.prev_consumed = Some(c);
        let Some((v, p)) = prev else { return Prediction::default() };
        let (yaw, pitch, jump) = observed_camera_delta(&v, view);
        let dt = c.frame_ns.saturating_sub(p.frame_ns);
        if reset || !c.compatible(p) || dt == 0 || dt > 120_000_000
            || yaw.hypot(pitch) > 0.61 || jump > 6.0 || (v.fov - view.fov).abs() > 0.12
            || dot3(axis(&v, 1), axis(view, 1)) < 0.9
        {
            self.orbit = Orbit::default();
            self.correction = [0.0; 2];
            self.lead = [0.0; 2];
            self.cam_rate = [0.0; 2];
            self.cam_rate_ns = 0;
            self.stick_mean = [0.0; 2];
            for a in [&mut self.mouse_yaw, &mut self.mouse_pitch] {
                a.reset();
            }
            return Prediction::default();
        }
        let mouse = [(c.mouse_x - p.mouse_x) as f64, (c.mouse_y - p.mouse_y) as f64];
        let stick = [(c.stick_x - p.stick_x) as f64 / STICK_SCALE, (c.stick_y - p.stick_y) as f64 / STICK_SCALE];
        let observed = [yaw, pitch];
        let error = [yaw - self.correction[0], pitch - self.correction[1]];
        if stick == [0.0; 2] {
            self.mouse_yaw.observe_mouse(mouse[0], yaw, c.scale[0], p.scale[0]);
            self.mouse_pitch.observe_mouse(mouse[1], pitch, c.scale[1], p.scale[1]);
        }
        // The title's own turn a second. A slow pan is smoothed over about a quarter of a second
        // and a fast turn over about a frame: foretelling from a rate doubles its unevenness, and
        // a slow pan's is all there is to see while a fast turn's start and stop must be followed.
        let seconds = dt as f64 * 1e-9;
        self.frame_s = if self.frame_s == 0.0 { seconds } else { self.frame_s + (seconds - self.frame_s) * 0.1 };
        let seen = [yaw / self.frame_s, pitch / self.frame_s];
        let fresh = self.cam_rate_ns != 0 && now.saturating_sub(self.cam_rate_ns) < 150_000_000;
        let speed = seen[0].hypot(seen[1]).max(self.cam_rate[0].hypot(self.cam_rate[1])).to_degrees();
        let quick = ((speed - 4.0) / 36.0).clamp(0.0, 1.0);
        let follow = if fresh { 1.0 - (-seconds / (0.27 - 0.233 * quick)).exp() } else { 1.0 };
        for i in 0..2 {
            self.cam_rate[i] += (seen[i] - self.cam_rate[i]) * follow;
        }
        self.cam_rate_ns = now;
        self.stick_mean = [stick[0] / seconds, stick[1] / seconds];
        let input_turn = mouse != [0.0; 2] || stick != [0.0; 2];
        if !c.first && !c.vehicle {
            self.orbit.observe(&v, view, input_turn);
        }
        // Prefer a newer validated viewport if the render thread has advanced.
        // Its consumed watermark replaces the old one for the residual only.
        let newer = self.latest.filter(|(n, b)| {
            let (x, y, d) = observed_camera_delta(view, n);
            delay == 0 && b.compatible(c) && b.frame_ns > c.frame_ns && b.frame_ns <= now
                && b.frame_ns - c.frame_ns < 55_000_000 && (n.fov - view.fov).abs() < 0.015
                && (b.mouse_x != c.mouse_x || b.mouse_y != c.mouse_y || b.stick_x != c.stick_x || b.stick_y != c.stick_y)
                && x.hypot(y) < 0.15 && d < 0.6 && dot3(axis(n, 1), axis(view, 1)) > 0.99
        });
        let (base, b) = newer.unwrap_or((*view, c));
        let (lx, ly, _) = observed_camera_delta(view, &base);
        let (mx, my) = if delay == 0 { self.live_mouse } else { self.live_mouse_at(now.saturating_sub(delay), b) };
        let remaining = [(mx - b.mouse_x) as f64, (my - b.mouse_y) as f64];
        let mut pad = [(self.consumed.stick_x - b.stick_x) as f64 / STICK_SCALE,
                       (self.consumed.stick_y - b.stick_y) as f64 / STICK_SCALE];
        let elapsed = now.saturating_sub(self.stick_last_ts_ns);
        if self.stick_last_ts_ns != 0 && elapsed < 50_000_000 {
            let (sx, sy) = stick_curve(self.stick_rx, self.stick_ry);
            let seconds = elapsed.min(35_000_000) as f64 * 1e-9;
            pad[0] += sx * seconds;
            pad[1] += sy * seconds;
        }
        let use_mouse = remaining != [0.0; 2] || (pad == [0.0; 2]
            && (mouse != [0.0; 2] || (stick == [0.0; 2] && b.mouse_ts >= b.stick_ts)));
        let ts = if use_mouse { b.mouse_ts } else { b.stick_ts };
        // The warp runs a few milliseconds sooner or later after the frame's input from one
        // frame to the next, while frames are shown at an even pace: the turn foretold is that
        // of an even time, with draw ahead and without.
        let consumed = if use_mouse { c.mouse_ts } else { c.stick_ts };
        let span = now.saturating_sub(consumed) as f64 * 1e-9;
        let mut even = 1.0;
        if consumed > 0 && span > 0.002 && span < 0.1 {
            self.span = if self.span == 0.0 { span } else { self.span + (span - self.span) * 0.08 };
            even = (self.span / span).clamp(0.6, 1.6);
        }
        let mut raw = [lx, ly];
        if ts > 0 && now.saturating_sub(ts) < 100_000_000 {
            // The even time from the input this is foretold from (the frame's, or a newer
            // frame's) to the warp.
            let whole = if self.span > 0.0 { self.span } else { span.min(0.1) };
            let reach = if span > 0.0 {
                whole * (now.saturating_sub(ts) as f64 * 1e-9 / span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let turn = if use_mouse {
                // Many counts are the turn itself. A few are one count more or less from frame
                // to frame, which on a slow pan is a large part of the camera's own step: there
                // the turn is the mouse's rate over the even time.
                let rate = self.mouse_rate(now).unwrap_or([0.0; 2]);
                let exact = ((remaining[0].hypot(remaining[1]) - 2.0) / 6.0).clamp(0.0, 1.0);
                let scale = [self.mouse_yaw.weighted_scale(), self.mouse_pitch.weighted_scale()];
                let turn: [f64; 2] = std::array::from_fn(|i| {
                    exact * scale[i] * remaining[i] * even + (1.0 - exact) * rate[i] * reach
                });
                let part = if reach > 0.0 { slow_fade(turn[0].hypot(turn[1]) / reach) } else { 1.0 };
                turn.map(|t| t * part)
            } else if pad != [0.0; 2] {
                self.stick_rate(now).map(|r| r * reach)
            } else {
                [0.0; 2]
            };
            for i in 0..2 {
                raw[i] += turn[i];
            }
        }
        // Reduce the spatial budget at longer native frame intervals. Smooth
        // changes to the correction, never the underlying rendered camera.
        let response = if c.first { 0.006 } else if c.vehicle { 0.022 } else { 0.013 };
        let alpha = 1.0 - (-seconds / response).exp();
        let time_gain = (0.0167 / seconds).clamp(0.45, 1.0);
        self.budget += (time_gain - self.budget) * 0.2;
        let profile = if c.first { 1.0 } else if c.vehicle { 0.36 } else { 0.68 };
        let zoom = (view.fov as f64 / 0.95).clamp(0.45, 1.0);
        let limit = (f32::from_bits(MAX_DEG_BITS.load(Ordering::Relaxed)) as f64).to_radians()
            * profile * self.budget * zoom;
        let ahead_on = f32::from_bits(AHEAD_BITS.load(Ordering::Relaxed)) > 0.0;
        let goal = radial_clamp([raw[0] - ahead[0], raw[1] - ahead[1]], limit);
        self.limit = limit;
        if ahead_on {
            // What is kept even is the whole lead of the picture over the title's own camera:
            // it grows gently, and it is taken back no faster than the camera itself still
            // moves its way, so the picture never steps backwards.
            let gentle = 1.0 - (-seconds / 0.05).exp();
            for i in 0..2 {
                let old = self.lead[i];
                // A lead the other way is first taken back, then grown from nothing.
                let want = if old * (ahead[i] + goal[i]) < 0.0 { 0.0 } else { ahead[i] + goal[i] };
                let quick = want.abs() < 0.5 * old.abs();
                // Input that has stopped or turned round takes the whole lead back at once, as far
                // as the camera's own step hides it.
                let mut step = (want - old) * if want == 0.0 { 1.0 } else if quick { alpha.max(0.88) } else { gentle };
                if step * old < 0.0 {
                    let most = take_back(old, observed[i]);
                    step = step.clamp(-most, most);
                }
                let mut lead = old + step;
                // A lead too small to see is none: left to halve for ever it would hold back the
                // lead of a turn the other way.
                if lead.abs() < 2e-5 {
                    lead = 0.0;
                }
                // While the lead grows the warp does not turn the frame back: the lead is at
                // least what the frame was drawn ahead by, up to what is wanted.
                if want.abs() > old.abs() && want * old >= 0.0 {
                    let way = want.signum();
                    let drawn = (ahead[i] * way).min(want.abs());
                    if lead * way < drawn {
                        lead = drawn * way;
                    }
                }
                self.correction[i] = lead - ahead[i];
            }
        } else {
            for i in 0..2 {
                let old = self.correction[i];
                let weight = if old * goal[i] < 0.0 || goal[i] == 0.0 { alpha.max(0.88) } else { alpha };
                self.correction[i] += (goal[i] - old) * weight;
            }
        }
        let mag = self.correction[0].hypot(self.correction[1]);
        if mag > limit {
            self.correction = self.correction.map(|x| x * limit / mag);
        }
        self.lead = [ahead[0] + self.correction[0], ahead[1] + self.correction[1]];
        // The stick needs no calibration. The mouse does, until its scale is known and held.
        let trusted = newer.is_some() || !use_mouse
            || [&self.mouse_yaw, &self.mouse_pitch].iter().any(|a| a.known && a.eased > 0.05);
        Prediction { turn: self.correction, radius: self.orbit.effective(), trusted,
            age_ms: if ts == 0 { 0.0 } else { (now.saturating_sub(ts) as f64 * 1e-6).min(100.0) },
            observed, error, raw, newer: newer.is_some() }
    }
}

impl ConsumedInput {
    fn compatible(self, other: Self) -> bool {
        self.generation == other.generation && self.first == other.first && self.vehicle == other.vehicle
    }
}

pub(crate) fn publish_view(view: Option<View>, c: ConsumedInput) {
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let latest = view.map(|v| (tracker.own_view(&v, None).0, c));
    tracker.latest = latest;
}

/// How many cameras drawn ahead are kept for their frames to be found by.
const AHEAD_KEPT: usize = 32;

/// Draw ahead: turns the camera the title is about to draw with (the rows right, forward, up and
/// position, as the title has them) by the turn foretold for the time until the frame's warp.
/// `origin` is what the title adds to the row's position for the one in the world. Called on the
/// title's camera thread.
pub fn draw_ahead(camera: &mut [[f32; 4]; 4], origin: [f64; 3]) {
    let part = f32::from_bits(AHEAD_BITS.load(Ordering::Relaxed)) as f64;
    if !active() || part <= 0.0 || look_locked() {
        return;
    }
    let row = |i: usize| -> [f64; 3] { std::array::from_fn(|c| f64::from(camera[i][c])) };
    let (right0, fwd0, up0, at0) = (row(0), row(1), row(2), row(3));
    if ![right0, fwd0, up0, at0, origin].iter().flatten().all(|v| v.is_finite()) {
        return;
    }
    let vehicle = VEHICLE.load(Ordering::Relaxed);
    let now = now_ns();
    let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
    let rate = tracker.turn_rate(now);
    let mut turn = rate.map(|r| r * tracker.ahead_lead * part);
    // No further than the warp can take back (see `AHEAD_REACH_BITS`).
    let most = (tracker.limit * f32::from_bits(AHEAD_REACH_BITS.load(Ordering::Relaxed)) as f64).min(0.06);
    let size = turn[0].hypot(turn[1]);
    if !size.is_finite() {
        return;
    }
    if size > most {
        turn = turn.map(|t| if most > 0.0 { t * most / size } else { 0.0 });
    }
    // Eased as it grows; taken back no faster than the camera itself still moves its way (as
    // the whole lead is in `predict`).
    let (last, moved) = match tracker.ahead_last {
        Some((ts, fwd)) if now.saturating_sub(ts) < 120_000_000 => {
            let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
            let yaw = (fwd[1] * fwd0[0] - fwd[0] * fwd0[1]).atan2(fwd[0] * fwd0[0] + fwd[1] * fwd0[1]);
            (tracker.ahead_turn, [yaw, elevation(fwd0) - elevation(fwd)])
        }
        _ => ([0.0; 2], [0.0; 2]),
    };
    for i in 0..2 {
        let target = if turn[i] * last[i] < 0.0 { 0.0 } else { turn[i] };
        let mut step = target - last[i];
        if step * last[i] < 0.0 {
            let most = take_back(last[i], moved[i]);
            step = step.clamp(-most, most);
        } else {
            step *= 0.5;
        }
        turn[i] = last[i] + step;
    }
    let mut size = turn[0].hypot(turn[1]);
    if size < 1e-5 {
        turn = [0.0; 2];
        size = 0.0;
    }
    tracker.ahead_turn = turn;
    tracker.ahead_last = Some((now, fwd0));
    let own = [right0, up0, fwd0.map(|v| -v)];
    let mut shift = [0.0; 3];
    if size >= 1e-5 {
        // As orbit_view turns: around the world's up, then around the camera's right.
        let w_up = [0.0, 0.0, 1.0];
        let right1 = norm3(rotate_axis(right0, w_up, -turn[0]));
        let fwd1 = norm3(rotate_axis(fwd0, w_up, -turn[0]));
        let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
        let bound = 1.48_f64.max(cur_pitch.abs());
        let dp = (cur_pitch + turn[1]).clamp(-bound, bound) - cur_pitch;
        let fwd2 = norm3(rotate_axis(fwd1, right1, dp));
        let up2 = norm3(cross3(right1, fwd2));
        let right2 = norm3(cross3(fwd2, up2));
        // The pivot stays where it is: position = pivot + radius * back.
        let radius = if FIRST_PERSON.load(Ordering::Relaxed) || vehicle {
            0.0
        } else {
            tracker.orbit.effective() * f32::from_bits(AHEAD_ORBIT_BITS.load(Ordering::Relaxed)) as f64
        };
        let moved: [f64; 3] = std::array::from_fn(|i| radius * (fwd0[i] - fwd2[i]));
        let gain = 0.3 / dot3(moved, moved).sqrt().max(0.3);
        for (i, v) in [right2, fwd2, up2].iter().enumerate() {
            for c in 0..3 {
                camera[i][c] = v[c] as f32;
            }
        }
        for c in 0..3 {
            // What the title's own position becomes, as the float it is kept in.
            camera[3][c] = (at0[c] + gain * moved[c]) as f32;
            shift[c] = f64::from(camera[3][c]) - at0[c];
        }
    } else {
        turn = [0.0; 2];
    }
    if tracker.ahead.len() >= AHEAD_KEPT {
        tracker.ahead.pop_front();
    }
    tracker.ahead.push_back(Ahead {
        ts_ns: now,
        back: std::array::from_fn(|i| -camera[1][i]),
        at: std::array::from_fn(|i| f64::from(camera[3][i]) + origin[i]),
        own,
        shift,
        turn,
    });
}

/// The most of a lead `old` (radians) that is taken back in a frame in which the title's own
/// camera turned by `moved`: the camera's whole own step. The title's camera stops within a frame
/// or two of the stick being let go, so a lead taken back slowly is still there when the camera
/// is at rest, and the picture is then seen to slide back; taken back within the camera's last
/// moving frames it only shortens their step, and the picture never steps backwards. What is
/// still left with the camera at rest settles in about three frames.
fn take_back(old: f64, moved: f64) -> f64 {
    let settle = (0.35 * old.abs()).max(0.0008);
    moved.abs().max(settle)
}

/// The part of a foretold turn that is made, by its speed (radians a second): none under a
/// degree a second, all of it from four. A lead that small cannot be seen, and its unevenness can.
fn slow_fade(speed: f64) -> f64 {
    let t = ((speed.to_degrees() - 1.0) / 3.0).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Default)]
struct Prediction {
    turn: [f64; 2],
    radius: f64,
    age_ms: f64,
    trusted: bool,
    observed: [f64; 2],
    error: [f64; 2],
    raw: [f64; 2],
    newer: bool,
}

fn radial_clamp(turn: [f64; 2], limit: f64) -> [f64; 2] {
    let mag = turn[0].hypot(turn[1]);
    if !mag.is_finite() || mag < 1e-10 { return [0.0; 2]; }
    turn.map(|x| x * soft_clamp(mag, limit) / mag)
}

fn axis(v: &View, row: usize) -> [f64; 3] {
    std::array::from_fn(|i| v.to_world[row][i])
}

// For an orbit around a fixed pivot, position = pivot + radius * camera_back.
// Reject poorly explained translation and inconsistent radius estimates.
#[derive(Default)]
struct Orbit {
    radius: f64,
    confidence: f64,
}

impl Orbit {
    fn observe(&mut self, prev: &View, cur: &View, driven: bool) {
        let back = std::array::from_fn(|i| cur.to_world[2][i] - prev.to_world[2][i]);
        let moved = std::array::from_fn(|i| cur.to_world[3][i] - prev.to_world[3][i]);
        let angle_sq = dot3(back, back);
        if !driven || angle_sq < 0.003_f64.powi(2) {
            if dot3(moved, moved) > 0.0004 { self.confidence *= 0.65; }
            return;
        }
        let r = dot3(moved, back) / angle_sq;
        let residual = std::array::from_fn(|i| moved[i] - r * back[i]);
        if !(0.45..=6.0).contains(&r) || dot3(residual, residual) > 0.12 * dot3(moved, moved) {
            self.confidence *= 0.55;
        } else if self.confidence < 0.05 {
            self.radius = r;
            self.confidence = 0.1;
        } else if (r - self.radius).abs() > 0.35 * self.radius {
            self.confidence *= 0.5;
        } else {
            self.radius += (r - self.radius) * 0.18;
            self.confidence = (self.confidence + 0.14).min(1.0);
        }
    }

    fn effective(&self) -> f64 {
        self.radius * ((self.confidence - 0.25) / 0.75).clamp(0.0, 1.0)
    }
}

static POSE: LazyPose = LazyPose::new();

struct LazyPose(OnceLock<Mutex<PoseTracker>>);
impl LazyPose {
    const fn new() -> Self {
        Self(OnceLock::new())
    }
    fn get(&self) -> &Mutex<PoseTracker> {
        self.0.get_or_init(|| Mutex::new(PoseTracker::new()))
    }
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, PoseTracker>> {
        self.get().lock()
    }

}

// ============================================================================
// 2. Camera Geometry & Matrix Helpers
// ============================================================================

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = dot3(v, v).sqrt();
    if l > 1e-12 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Rodrigues rotation of `v` around unit axis `k` by `angle` radians.
fn rotate_axis(v: [f64; 3], k: [f64; 3], angle: f64) -> [f64; 3] {
    let (s, c) = angle.sin_cos();
    let kxv = cross3(k, v);
    let kdv = dot3(k, v);
    [
        v[0] * c + kxv[0] * s + k[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + k[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + k[2] * kdv * (1.0 - c),
    ]
}

/// Soft-knee clamp so fast flicks saturate smoothly below `limit`.
#[inline]
pub(crate) fn soft_clamp(x: f64, limit: f64) -> f64 {
    if limit <= 0.0 {
        return 0.0;
    }
    let knee = limit * 0.75;
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let span = limit - knee;
        let out = knee + span * (excess / (excess + span));
        out.copysign(x)
    }
}

/// Yaw around world Z and pitch from elevation, matching orbit_view.
pub(crate) fn observed_camera_delta(prev: &View, cur: &View) -> (f64, f64, f64) {
    let f_prev = [-prev.to_world[2][0], -prev.to_world[2][1], -prev.to_world[2][2]];
    let f_cur = axis(cur, 2).map(|x| -x);
    let dyaw = (f_prev[1] * f_cur[0] - f_prev[0] * f_cur[1])
        .atan2(f_prev[0] * f_cur[0] + f_prev[1] * f_cur[1]);
    let elevation = |f: [f64; 3]| f[2].atan2(f[0].hypot(f[1]));
    let dpitch = elevation(f_cur) - elevation(f_prev);
    let dx = cur.to_world[3][0] - prev.to_world[3][0];
    let dy = cur.to_world[3][1] - prev.to_world[3][1];
    let dz = cur.to_world[3][2] - prev.to_world[3][2];
    (dyaw, dpitch, (dx * dx + dy * dy + dz * dz).sqrt())
}

/// Builds a target [`View`] rotated from `rendered` by `(yaw_right_rad, pitch_up_rad)`.
#[cfg(test)]
fn build_target_view(rendered: &View, yaw: f64, pitch: f64) -> View {
    orbit_view(rendered, yaw, pitch, 0.0)
}

fn orbit_view(rendered: &View, yaw_right_rad: f64, pitch_up_rad: f64, radius: f64) -> View {
    let right0 = [rendered.to_world[0][0], rendered.to_world[0][1], rendered.to_world[0][2]];
    let back0 = [rendered.to_world[2][0], rendered.to_world[2][1], rendered.to_world[2][2]];
    let fwd0 = [-back0[0], -back0[1], -back0[2]];
    let pos0 = [rendered.to_world[3][0], rendered.to_world[3][1], rendered.to_world[3][2]];

    let w_up = [0.0, 0.0, 1.0]; // Z-up even at steep pitch.
    let yaw_angle = -yaw_right_rad;
    let right1 = norm3(rotate_axis(right0, w_up, yaw_angle));
    let fwd1 = norm3(rotate_axis(fwd0, w_up, yaw_angle));

    let cur_pitch = dot3(fwd1, w_up).clamp(-1.0, 1.0).asin();
    const MAX_PITCH: f64 = 1.48;
    let bound = MAX_PITCH.max(cur_pitch.abs());
    let clamped_dp = (cur_pitch + pitch_up_rad).clamp(-bound, bound) - cur_pitch;

    let fwd2 = norm3(rotate_axis(fwd1, right1, clamped_dp));
    let up2 = norm3(cross3(right1, fwd2));
    let right2 = norm3(cross3(fwd2, up2));
    let back2 = [-fwd2[0], -fwd2[1], -fwd2[2]];

    // Keep the inferred pivot stationary. Bound translation at 5 cm even
    // if a noisy radius estimate coincides with a fast turn.
    let shift = std::array::from_fn(|i| radius * (back2[i] - back0[i]));
    let gain = 0.05 / dot3(shift, shift).sqrt().max(0.05);
    let pos0 = std::array::from_fn(|i| pos0[i] + gain * shift[i]);
    let to_world = [
        [right2[0], right2[1], right2[2], 0.0],
        [up2[0], up2[1], up2[2], 0.0],
        [back2[0], back2[1], back2[2], 0.0],
        [pos0[0], pos0[1], pos0[2], 1.0],
    ];
    let from_world = [
        [right2[0], up2[0], back2[0], 0.0],
        [right2[1], up2[1], back2[1], 0.0],
        [right2[2], up2[2], back2[2], 0.0],
        [-dot3(pos0, right2), -dot3(pos0, up2), -dot3(pos0, back2), 1.0],
    ];
    View {
        to_world,
        from_world,
        to_clip: rendered.to_clip,
        from_clip: rendered.from_clip,
        near: rendered.near,
        far: rendered.far,
        fov: rendered.fov,
        aspect: rendered.aspect,
    }
}

#[inline]
fn to_f32_16(m: &[[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = m[r][c] as f32;
        }
    }
    out
}

// ============================================================================
// 3. NVIDIA Reflex 2 (`nvngx_latewarp.dll`) Discovery & Direct NGX Backend
// ============================================================================

/// Searches standard VODKA and NVIDIA NGX folders for `nvngx_latewarp.dll`.
pub fn latewarp_dll_path() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["LARP_LATEWARP_PATH", "LARP_DLSS_PATH", "LARP_STREAMLINE_DIR"] {
                if let Ok(val) = std::env::var(var) {
                    let trimmed = val.trim();
                    if !trimmed.is_empty() {
                        candidates.push(PathBuf::from(trimmed));
                    }
                }
            }
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                candidates.push(dir.to_path_buf());
                candidates.push(dir.join("dlss"));
                candidates.push(dir.join("streamline"));
            }
            for dir in &candidates {
                let dll = dir.join("nvngx_latewarp.dll");
                if dll.is_file() {
                    return Some(dll);
                }
            }
            let ota_root = Path::new(r"C:\ProgramData\NVIDIA\NGX\models\latewarp");
            if let Some(found) = find_file_recursive(ota_root, "nvngx_latewarp.dll", 4) {
                return Some(found);
            }
            None
        })
        .clone()
}

fn find_file_recursive(dir: &Path, target: &str, max_depth: usize) -> Option<PathBuf> {
    if max_depth == 0 || !dir.is_dir() {
        return None;
    }
    let entries = std::fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(target))
        {
            return Some(p);
        }
        if p.is_dir()
            && let Some(hit) = find_file_recursive(&p, target, max_depth - 1)
        {
            return Some(hit);
        }
    }
    None
}

/// Directory containing `nvngx_latewarp.dll`, used by `dlss::prepare` to add it
/// to NGX's `CommonInfo.PathListInfo`.
pub(crate) fn latewarp_search_dir() -> Option<String> {
    latewarp_dll_path().and_then(|p| p.parent().map(|d| d.to_string_lossy().into_owned()))
}

struct NgxLatewarpState {
    params: *mut crate::dlss::Params,
    handle: *mut c_void,
    width: u32,
    height: u32,
    frame_id: u32,
    /// Stable storage for the 4 camera matrices passed by pointer to NGX Evaluate.
    mats: [[f32; 16]; 4],
    failed: bool,
}

// SAFETY: Accessed strictly under `ENGINE` mutex and `dlss::lock()`.
unsafe impl Send for NgxLatewarpState {}

impl NgxLatewarpState {
    fn new() -> Option<Self> {
        if latewarp_dll_path().is_none() {
            return None;
        }
        let ngx = crate::dlss::ngx()?;
        let _guard = crate::dlss::lock();
        let mut params = std::ptr::null_mut();
        // SAFETY: NGX core export, writes valid parameter block pointer.
        let r = unsafe { (ngx.allocate)(&mut params) };
        if !crate::dlss::succeeded(r) || params.is_null() {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): AllocateParameters failed"
            );
            return None;
        }
        tracing::info!(
            dll = %latewarp_dll_path().unwrap_or_default().display(),
            "frame warp: NVIDIA Reflex 2 NGX backend initialized (feature 15, 4-matrix gather path)"
        );
        Some(Self {
            params,
            handle: std::ptr::null_mut(),
            width: 0,
            height: 0,
            frame_id: 0,
            mats: [[0.0; 16]; 4],
            failed: false,
        })
    }

    fn release_feature(&mut self) {
        if !self.handle.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: handle created by `ngx.create`.
            unsafe { (ngx.release)(self.handle) };
        }
        self.handle = std::ptr::null_mut();
        self.width = 0;
        self.height = 0;
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        hudless: &ID3D12Resource,
        depth: &ID3D12Resource,
        output: &ID3D12Resource,
        out_size: [u32; 2],
        depth_size: [u32; 2],
        depth_inverted: bool,
        target: &View,
        rendered: &View,
    ) -> bool {
        if self.failed {
            return false;
        }
        let Some(ngx) = crate::dlss::ngx() else {
            self.failed = true;
            return false;
        };
        let _guard = crate::dlss::lock();
        let map = crate::dlss::Map {
            params: self.params,
            layout: ngx.layout,
        };

        if self.handle.is_null() || self.width != out_size[0] || self.height != out_size[1] {
            if !self.handle.is_null() {
                // SAFETY: caller ensures GPU idle on resize.
                unsafe { (ngx.release)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
            map.set_u32(c"Latewarp.Output.Width", out_size[0]);
            map.set_u32(c"Latewarp.Output.Height", out_size[1]);
            let mut handle = std::ptr::null_mut();
            // SAFETY: valid command list, feature ID 15, live params.
            let r = unsafe {
                (ngx.create)(list.as_raw(), NGX_FEATURE_LATEWARP, self.params, &mut handle)
            };
            if !crate::dlss::succeeded(r) || handle.is_null() {
                tracing::warn!(
                    result = format_args!("{r:#x}"),
                    width = out_size[0],
                    height = out_size[1],
                    "frame warp (Reflex 2): CreateFeature(15) failed"
                );
                self.failed = true;
                return false;
            }
            self.handle = handle;
            self.width = out_size[0];
            self.height = out_size[1];
            tracing::info!(
                width = out_size[0],
                height = out_size[1],
                "frame warp (Reflex 2): NGX feature 15 created"
            );
        }

        // Populate the 4 row-major camera matrices and leave `Latewarp.MatrixBuffer`
        // null so `nvngx_latewarp.dll` selects Kernel D (clean single-pass gather,
        // no scatter holes or blue-noise dither) whenever rotation < 2.0 deg.
        self.mats[0] = to_f32_16(&target.from_world);
        self.mats[1] = to_f32_16(&target.to_clip);
        self.mats[2] = to_f32_16(&rendered.from_world);
        self.mats[3] = to_f32_16(&rendered.to_clip);

        map.set_resource(c"Latewarp.HudlessColor", hudless.as_raw());
        map.set_resource(c"Depth", depth.as_raw());
        map.set_resource(c"Output", output.as_raw());
        map.set_resource(c"Latewarp.Backbuffer", std::ptr::null_mut());
        map.set_resource(c"Latewarp.UIColorAlpha", std::ptr::null_mut());
        map.set_resource(c"MotionVectors", std::ptr::null_mut());
        map.set_resource(c"Latewarp.NoWarpMask", std::ptr::null_mut());
        map.set_resource(c"Latewarp.MatrixBuffer", std::ptr::null_mut());

        map.set_pointer(c"Latewarp.WorldToViewMatrix", self.mats[0].as_ptr().cast());
        map.set_pointer(c"Latewarp.ViewToClipMatrix", self.mats[1].as_ptr().cast());
        map.set_pointer(
            c"Latewarp.PrevRenderedWorldToViewMatrix",
            self.mats[2].as_ptr().cast(),
        );
        map.set_pointer(
            c"Latewarp.PrevRenderedViewToClipMatrix",
            self.mats[3].as_ptr().cast(),
        );

        let set_rect = |bx: &std::ffi::CStr,
                        by: &std::ffi::CStr,
                        bw: &std::ffi::CStr,
                        bh: &std::ffi::CStr,
                        w: u32,
                        h: u32| {
            map.set_u32(bx, 0);
            map.set_u32(by, 0);
            map.set_u32(bw, w);
            map.set_u32(bh, h);
        };
        set_rect(
            c"Latewarp.HudlessColor.Subrect.Base.X",
            c"Latewarp.HudlessColor.Subrect.Base.Y",
            c"Latewarp.HudlessColor.Subrect.Width",
            c"Latewarp.HudlessColor.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Output.Subrect.Base.X",
            c"Latewarp.Output.Subrect.Base.Y",
            c"Latewarp.Output.Subrect.Width",
            c"Latewarp.Output.Subrect.Height",
            out_size[0],
            out_size[1],
        );
        set_rect(
            c"Latewarp.Depth.Subrect.Base.X",
            c"Latewarp.Depth.Subrect.Base.Y",
            c"Latewarp.Depth.Subrect.Width",
            c"Latewarp.Depth.Subrect.Height",
            depth_size[0],
            depth_size[1],
        );

        map.set_i32(c"Latewarp.DepthInverted", i32::from(depth_inverted));
        map.set_i32(c"Latewarp.IsRenderedFrame", 0);
        map.set_u32(c"Latewarp.EvalFlags", 0);
        map.set_u32(c"Latewarp.UsePremultiplyUIAlpha", 0);
        self.frame_id = self.frame_id.wrapping_add(1);
        map.set_u32(c"Latewarp.FrameID", self.frame_id);

        // SAFETY: inputs in NON_PIXEL_SHADER_RESOURCE, output in UNORDERED_ACCESS,
        // `self.mats` lives throughout the evaluate call.
        let r = unsafe { (ngx.evaluate)(list.as_raw(), self.handle, self.params, std::ptr::null()) };
        if !crate::dlss::succeeded(r) {
            tracing::warn!(
                result = format_args!("{r:#x}"),
                "frame warp (Reflex 2): EvaluateFeature failed"
            );
            self.failed = true;
            return false;
        }
        true
    }
}

impl Drop for NgxLatewarpState {
    fn drop(&mut self) {
        self.release_feature();
        if !self.params.is_null()
            && let Some(ngx) = crate::dlss::ngx()
        {
            let _guard = crate::dlss::lock();
            // SAFETY: params allocated by `ngx.allocate`.
            unsafe { (ngx.destroy)(self.params) };
        }
    }
}

// ============================================================================
// 4. GPU Timestamp Timer & Frame Warp Engine
// ============================================================================

struct GpuTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    ptr: *const u64,
    freq: u64,
    has_sample: bool,
}

// SAFETY: accessed strictly under `ENGINE` mutex.
unsafe impl Send for GpuTimer {}

impl GpuTimer {
    fn new(host: &Host) -> Option<Self> {
        let freq = host.graphics_timestamp_frequency()?;
        let qdesc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: 2,
            NodeMask: 0,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: valid device & query heap desc.
        unsafe { host.device.CreateQueryHeap(&qdesc, &mut heap) }.ok()?;
        let heap = heap?;
        let rheap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rdesc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 256,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut readback: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation & persistent map.
        unsafe {
            host.device.CreateCommittedResource(
                &rheap,
                D3D12_HEAP_FLAG_NONE,
                &rdesc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback,
            )
        }
        .ok()?;
        let readback = readback?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: 16 };
        // SAFETY: persistent readback mapping.
        unsafe { readback.Map(0, Some(&range), Some(&mut ptr)) }.ok()?;
        Some(Self {
            heap,
            readback,
            ptr: ptr.cast::<u64>(),
            freq,
            has_sample: false,
        })
    }

    fn read_last_us(&self) -> Option<u32> {
        if !self.has_sample || self.freq == 0 {
            return None;
        }
        // SAFETY: mapped readback buffer holds 2 u64 timestamps.
        let (t0, t1) = unsafe { (*self.ptr, *self.ptr.add(1)) };
        if t1 > t0 {
            let us = ((t1 - t0) as f64 * 1_000_000.0 / self.freq as f64).round() as u32;
            (us <= 50_000).then_some(us)
        } else {
            None
        }
    }

    unsafe fn begin(&self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
        }
    }

    unsafe fn end(&mut self, list: &ID3D12GraphicsCommandList) {
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(
                &self.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.readback,
                0,
            );
        }
        self.has_sample = true;
    }
}

/// Inputs captured from `dlssfg` for a single presenting frame.
pub(crate) struct WarpFrameInputs {
    pub(crate) depth: ID3D12Resource,
    pub(crate) depth_size: [u32; 2],
    pub(crate) depth_inverted: bool,
    pub(crate) reset: bool,
    pub(crate) view: View,
    pub(crate) consumed: ConsumedInput,
}

struct FrameWarpEngine {
    ngx: Option<NgxLatewarpState>,
    ngx_tried: bool,
    output: Option<ID3D12Resource>,
    out_size: [u32; 2],
    out_fmt: DXGI_FORMAT,
    timer: Option<GpuTimer>,
    frame_counter: u64,
    last_log: Option<Instant>,
}

// SAFETY: Accessed strictly under `ENGINE` mutex.
unsafe impl Send for FrameWarpEngine {}

impl FrameWarpEngine {
    fn new() -> Self {
        Self {
            ngx: None,
            ngx_tried: false,
            output: None,
            out_size: [0, 0],
            out_fmt: DXGI_FORMAT_UNKNOWN,
            timer: None,
            frame_counter: 0,
            last_log: None,
        }
    }

    fn ensure_output(&mut self, device: &ID3D12Device, size: [u32; 2], fmt: DXGI_FORMAT) -> bool {
        if self.output.is_some() && self.out_size == size && self.out_fmt == fmt {
            return true;
        }
        self.output = None;
        let uav_fmt = uav_compatible_format(fmt);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: uav_fmt,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain UAV-capable default-heap texture creation.
        if unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                None,
                &mut out,
            )
        }
        .is_err()
        {
            return false;
        }
        self.output = out;
        self.out_size = size;
        self.out_fmt = fmt;
        true
    }

    fn before_resize(&mut self) {
        if let Some(ref mut ngx) = self.ngx {
            ngx.release_feature();
        }
        self.output = None;
        self.out_size = [0, 0];
    }
}

fn engine() -> &'static Mutex<FrameWarpEngine> {
    static ENG: OnceLock<Mutex<FrameWarpEngine>> = OnceLock::new();
    ENG.get_or_init(|| Mutex::new(FrameWarpEngine::new()))
}

/// Releases resolution-dependent Frame Warp textures before swapchain resize.
pub(crate) fn before_resize() {
    if !active() {
        return;
    }
    if let Ok(mut eng) = engine().lock() {
        eng.before_resize();
    }
}

fn uav_compatible_format(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

fn transition(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Records NVIDIA Reflex 2 Frame Warp on `list`, warping the HUDless 3D scene
/// (`hudless_tex`, in `hudless_state`, restored on exit) into a UAV output
/// texture left in `COPY_SOURCE` for the caller to copy to the swapchain back
/// buffer before HUD/UI compositing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_warp(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    hudless_tex: &ID3D12Resource,
    hudless_state: D3D12_RESOURCE_STATES,
    out_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
    inputs: &WarpFrameInputs,
    fg_active: bool,
) -> Option<ID3D12Resource> {
    // No target camera stands for this frame until it is warped below.
    *LAST_TARGET.lock().unwrap_or_else(|e| e.into_inner()) = None;
    if mode() == Mode::Off {
        return None;
    }
    if fg_active && !WITH_FG.load(Ordering::Relaxed) {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    let now = now_ns();
    let delay_ns =
        (f32::from_bits(INPUT_DELAY_MS_BITS.load(Ordering::Relaxed)) as f64 * 1_000_000.0) as u64;

    let c = inputs.consumed;
    let pred = {
        let mut tracker = POSE.lock().unwrap_or_else(|e| e.into_inner());
        let reset = inputs.reset || look_locked() || c.generation != GENERATION.load(Ordering::Acquire)
            || c.first != FIRST_PERSON.load(Ordering::Relaxed) || c.vehicle != VEHICLE.load(Ordering::Relaxed);
        let (own, ahead) = tracker.own_view(&inputs.view, Some(now));
        let pred = tracker.predict(&own, c, now, delay_ns, reset, ahead);
        if TRACE.load(Ordering::Relaxed) && f32::from_bits(AHEAD_BITS.load(Ordering::Relaxed)) > 0.0 {
            let [found, by_turn, missed] = std::mem::take(&mut tracker.ahead_found);
            tracing::info!(frame_ns = c.frame_ns, ahead = ?ahead, lead_ms = tracker.ahead_lead * 1e3, found, by_turn, missed,
                nearest = ?tracker.ahead_nearest, "frame warp: drawn ahead (radians)");
        }
        pred
    };
    TRUSTED_NOW.store(pred.trusted, Ordering::Relaxed);
    let [dyaw, dpitch] = pred.turn;
    let turn_deg = dyaw.hypot(dpitch).to_degrees();
    let age_ms = pred.age_ms;
    LAST_AGE_MS_X10.store((age_ms * 10.0).round() as u32, Ordering::Relaxed);
    LAST_WARP_DEG_X100.store((turn_deg * 100.0).round() as u32, Ordering::Relaxed);
    if TRACE.load(Ordering::Relaxed) {
        tracing::info!(frame_ns = c.frame_ns, mouse_ns = c.mouse_ts, pad_ns = c.stick_ts,
            first = c.first, vehicle = c.vehicle, observed = ?pred.observed, raw = ?pred.raw,
            applied = ?pred.turn, next_frame_residual = ?pred.error, radius = pred.radius,
            newer = pred.newer, age_ms, "frame warp: camera trace (radians)");
    }

    if turn_deg < 0.02 {
        return None;
    }

    let mut eng = engine().lock().unwrap_or_else(|e| e.into_inner());
    if !eng.ngx_tried {
        eng.ngx_tried = true;
        eng.ngx = NgxLatewarpState::new();
    }
    if eng.ngx.is_none() {
        return None;
    }
    if !eng.ensure_output(&host.device, out_size, color_fmt) {
        return None;
    }
    let output = eng.output.as_ref()?.clone();

    let orbit = f32::from_bits(ORBIT_BITS.load(Ordering::Relaxed)) as f64;
    let target_view = orbit_view(&inputs.view, dyaw, dpitch, pred.radius * orbit);

    eng.frame_counter = eng.frame_counter.wrapping_add(1);
    if eng.timer.is_none() {
        eng.timer = GpuTimer::new(host);
    }
    if let Some(ref timer) = eng.timer
        && let Some(us) = timer.read_last_us()
    {
        LAST_GPU_US.store(us, Ordering::Relaxed);
    }
    let time_this = eng.frame_counter % 8 == 1 && eng.timer.is_some();

    let src_needs_barrier = hudless_state != D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    // SAFETY: valid open graphics command list, live resources, states restored before return.
    unsafe {
        let mut pre = Vec::with_capacity(2);
        if src_needs_barrier {
            pre.push(transition(
                hudless_tex,
                hudless_state,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            ));
        }
        pre.push(transition(
            &output,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        ));
        list.ResourceBarrier(&pre);

        if time_this && let Some(ref timer) = eng.timer {
            timer.begin(list);
        }
    }

    // With a mirrored margin around the picture and the depth (see section 5), the
    // warp has something other than the repeated edge line to bring in at the edges.
    let padded =
        record_padded_inputs(host, list, hudless_tex, &inputs.depth, out_size, inputs.depth_size, color_fmt);
    let ok = eng.ngx.as_mut().is_some_and(|ngx| match &padded {
        Some(p) => ngx.evaluate(
            list,
            &p.color,
            &p.depth,
            &p.out,
            p.size,
            p.depth_size,
            inputs.depth_inverted,
            &padded_view(&target_view, p.scale),
            &padded_view(&inputs.view, p.scale),
        ),
        None => ngx.evaluate(
            list,
            hudless_tex,
            &inputs.depth,
            &output,
            out_size,
            inputs.depth_size,
            inputs.depth_inverted,
            &target_view,
            &inputs.view,
        ),
    });
    if ok && let Some(p) = &padded {
        record_padded_output(list, p, &output, out_size);
    }

    // SAFETY: restore states so caller finds `hudless_tex` in `hudless_state` and `output` in `COPY_SOURCE`.
    unsafe {
        if time_this && let Some(ref mut timer) = eng.timer {
            timer.end(list);
        }
        let mut post = Vec::with_capacity(2);
        post.push(transition(
            &output,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        ));
        if src_needs_barrier {
            post.push(transition(
                hudless_tex,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                hudless_state,
            ));
        }
        list.ResourceBarrier(&post);
    }

    if !ok {
        SKIPPED_FRAMES.fetch_add(1, Ordering::Relaxed);
        return None;
    }

    ACTIVE_BACKEND.store(1, Ordering::Relaxed);
    let warped = WARPED_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let should_log = eng
        .last_log
        .is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5));
    if should_log {
        eng.last_log = Some(Instant::now());
        tracing::info!(
            gpu_us = LAST_GPU_US.load(Ordering::Relaxed),
            age_ms = format_args!("{age_ms:.1}"),
            warp_deg = format_args!("{turn_deg:.2}"),
            warped,
            first_person = FIRST_PERSON.load(Ordering::Relaxed),
            "frame warp (Reflex 2): telemetry"
        );
    }

    *LAST_TARGET.lock().unwrap_or_else(|e| e.into_inner()) = Some(target_view);
    Some(output)
}

// ---------------------------------------------------------------------------
// DLSS-G bidirectional distortion field (Frame Warp together with frame generation)
// ---------------------------------------------------------------------------
//
// With `LARP_FRAME_WARP_WITH_FG=1` the HUD-less picture and the back buffer DLSS-G
// gets are warped, while the depth, the motion vectors and the camera constants it
// gets are those of the rendered view. Streamline has an input for that case,
// `kBufferTypeBidirectionalDistortionField`: RG is the displacement from a
// distorted (warped) pixel to its undistorted one, BA the displacement from an
// undistorted pixel to its distorted one, in UV. This pass writes it at half the
// window's size from the frame's depth and the rendered and target cameras.
//
// `LARP_FRAME_WARP_FG_FIELD=0` turns it off (the build then behaves as upstream).
// `LARP_FRAME_WARP_FG_FIELD_UNITS=mvec` writes the displacements in the motion
// vector buffer's own units (UV over `mvecScale`) instead of UV.

/// The warp's target camera of the frame `record_warp` last warped on this thread's
/// list; taken by `record_distortion_field`.
static LAST_TARGET: Mutex<Option<View>> = Mutex::new(None);
static FIELD_REFUSED: AtomicBool = AtomicBool::new(false);
static FIELD_TAGGED: AtomicU64 = AtomicU64::new(0);
static FIELD_WARPED: AtomicU64 = AtomicU64::new(0);

/// (on, in motion vector units).
fn fg_field_settings() -> (bool, bool) {
    static SET: OnceLock<(bool, bool)> = OnceLock::new();
    *SET.get_or_init(|| {
        let on = std::env::var("LARP_FRAME_WARP_FG_FIELD")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
            .unwrap_or(true);
        let mvec = std::env::var("LARP_FRAME_WARP_FG_FIELD_UNITS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("mvec"));
        tracing::info!(
            on,
            units = if mvec { "mvec" } else { "uv" },
            "frame warp: DLSS-G distortion field (LARP_FRAME_WARP_FG_FIELD, LARP_FRAME_WARP_FG_FIELD_UNITS)"
        );
        (on, mvec)
    })
}

/// Whether frames warped under frame generation also get a distortion field.
pub(crate) fn fg_field_active() -> bool {
    with_fg_active() && fg_field_settings().0 && !FIELD_REFUSED.load(Ordering::Relaxed)
}

/// Streamline refused a tag set with the field in it: no more fields this run.
pub(crate) fn fg_field_refused() {
    if !FIELD_REFUSED.swap(true, Ordering::Relaxed) {
        tracing::warn!("frame warp: Streamline refused the distortion field tag; the field is off for this run");
    }
}

const FIELD_HLSL: &str = r#"
cbuffer Cb : register(b0) {
    row_major float4x4 g_rendered_to_target;
    float2 g_inv_size;
    float2 g_depth_size;
    float2 g_scale;
    uint g_zero;
    uint g_pad;
};
Texture2D<float> g_depth : register(t0);
RWTexture2D<float4> g_field : register(u0);

// Where an undistorted (rendered) pixel is shown after the warp.
float2 forward(float2 uv) {
    int2 p = clamp(int2(uv * g_depth_size), int2(0, 0), int2(g_depth_size) - int2(1, 1));
    float d = g_depth.Load(int3(p, 0));
    float4 c = mul(float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0), g_rendered_to_target);
    if (c.w <= 1e-6) {
        return uv;
    }
    return float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (g_zero != 0u) {
        g_field[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    float2 uv = (float2(id.xy) + 0.5) * g_inv_size;
    float2 ba = forward(uv) - uv;
    // The inverse: a first guess, then two rounds of fixed-point refinement.
    float2 s = uv - ba;
    s -= forward(s) - uv;
    s -= forward(s) - uv;
    float2 rg = s - uv;
    // Nothing moves by more than a tenth of the screen; such a value is a bad depth.
    rg = clamp(rg, -0.1, 0.1);
    ba = clamp(ba, -0.1, 0.1);
    g_field[id.xy] = float4(rg * g_scale, ba * g_scale);
}
"#;

#[repr(C)]
struct FieldCb {
    rendered_to_target: [f32; 16],
    inv_size: [f32; 2],
    depth_size: [f32; 2],
    scale: [f32; 2],
    zero: u32,
    pad: u32,
}

const FIELD_SLOTS: u32 = 64;
const FIELD_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const FIELD_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

struct FieldPass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    cpu_base: usize,
    gpu_base: u64,
    step: u32,
    next_slot: u32,
    field: Option<ID3D12Resource>,
    size: [u32; 2],
    last_log: Option<Instant>,
}

// SAFETY: accessed strictly under the `field_pass` mutex.
unsafe impl Send for FieldPass {}

impl FieldPass {
    fn new(device: &ID3D12Device, hlsl: &str) -> windows::core::Result<Self> {
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 1,
            },
        ];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: (size_of::<FieldCb>() / 4) as u32,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 0,
            pStaticSamplers: std::ptr::null(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let mut rs_blob: Option<ID3DBlob> = None;
        // SAFETY: a valid root signature description; out pointer ours.
        unsafe { D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)? };
        let rs_blob = rs_blob.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the blob's own bytes.
        let root: ID3D12RootSignature = unsafe {
            let bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            device.CreateRootSignature(0, bytes)?
        };
        let code = crate::host::compile(hlsl, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::ManuallyDrop::new(Some(root.clone())),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        };
        // SAFETY: the root signature and the bytecode live through the call.
        let pso: windows::core::Result<ID3D12PipelineState> = unsafe { device.CreateComputePipelineState(&desc) };
        // SAFETY: the description's own reference, dropped once.
        unsafe { std::mem::ManuallyDrop::drop(&mut desc.pRootSignature) };
        let pso = pso?;
        let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: FIELD_SLOTS * 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        // SAFETY: plain descriptor heap creation.
        let heap: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&heap_desc)? };
        // SAFETY: the heap's own handles.
        let (cpu_base, gpu_base, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV),
            )
        };
        Ok(Self { root, pso, heap, cpu_base, gpu_base, step, next_slot: 0, field: None, size: [0, 0], last_log: None })
    }

    fn ensure_field(&mut self, device: &ID3D12Device, size: [u32; 2]) -> Option<ID3D12Resource> {
        if self.size == size
            && let Some(field) = &self.field
        {
            return Some(field.clone());
        }
        // Lists that read the old one hold their own reference (`dlssfg` retires it).
        self.field = None;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: FIELD_FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain UAV-capable default-heap texture creation.
        if let Err(e) = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, FIELD_REST, None, &mut made) } {
            tracing::warn!(error = %e, width = size[0], height = size[1], "frame warp: the distortion field texture was not made");
            return None;
        }
        self.field = made;
        self.size = size;
        self.field.clone()
    }
}

struct FieldState {
    pass: Option<FieldPass>,
    failed: bool,
}

fn field_pass() -> &'static Mutex<FieldState> {
    static PASS: OnceLock<Mutex<FieldState>> = OnceLock::new();
    PASS.get_or_init(|| Mutex::new(FieldState { pass: None, failed: false }))
}

fn field_depth_srv(fmt: DXGI_FORMAT) -> DXGI_FORMAT {
    match fmt {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        other => other,
    }
}

/// Records the distortion field of the frame `record_warp` was just asked to warp
/// on `list`: the mapping between `rendered` and the warp's target camera, or zeros
/// when that frame was not warped. `depth` is the frame's depth copy in its state of
/// rest (`NON_PIXEL_SHADER_RESOURCE`), `depth_size` the part of it the frame uses.
/// The texture comes back in that same state of rest, to be tagged on `list`.
pub(crate) fn record_distortion_field(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    depth_size: [u32; 2],
    window: [u32; 2],
    rendered: &View,
    mvec_scale: [f32; 2],
) -> Option<ID3D12Resource> {
    let target = LAST_TARGET.lock().unwrap_or_else(|e| e.into_inner()).take();
    if !fg_field_active() {
        return None;
    }
    let mut state = field_pass().lock().unwrap_or_else(|e| e.into_inner());
    if state.failed {
        return None;
    }
    if state.pass.is_none() {
        match FieldPass::new(&host.device, FIELD_HLSL) {
            Ok(pass) => state.pass = Some(pass),
            Err(e) => {
                tracing::warn!(error = %e, "frame warp: the distortion field pass was not made; no field this run");
                state.failed = true;
                return None;
            }
        }
    }
    let pass = state.pass.as_mut()?;
    let size = [(window[0] / 2).max(1), (window[1] / 2).max(1)];
    let field = pass.ensure_field(&host.device, size)?;

    let mvec = fg_field_settings().1;
    let scale = if mvec {
        let inv = |s: f32| if s.is_finite() && s.abs() > 1e-12 { 1.0 / s } else { 1.0 };
        [inv(mvec_scale[0]), inv(mvec_scale[1])]
    } else {
        [1.0, 1.0]
    };
    let mut cb = FieldCb {
        rendered_to_target: [0.0; 16],
        inv_size: [1.0 / size[0] as f32, 1.0 / size[1] as f32],
        depth_size: [depth_size[0].max(1) as f32, depth_size[1].max(1) as f32],
        scale,
        zero: 1,
        pad: 0,
    };
    if let Some(target) = target.as_ref() {
        cb.rendered_to_target = to_f32_16(&rendered.clip_to_clip_of(target));
        cb.zero = 0;
    }

    let slot = pass.next_slot % FIELD_SLOTS;
    pass.next_slot = pass.next_slot.wrapping_add(1);
    let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu_base + ((slot * 2 + i) as usize) * (pass.step as usize) };
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu_base + u64::from(slot * 2) * u64::from(pass.step) };
    // SAFETY: a live texture of ours.
    let depth_fmt = unsafe { depth.GetDesc() }.Format;
    let srv_depth = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: field_depth_srv(depth_fmt),
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    let uav_field = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: FIELD_FORMAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
    };
    // SAFETY: an open list of ours; live resources; descriptors of a ring slot of our
    // own heap; the field is left in its state of rest.
    unsafe {
        host.device.CreateShaderResourceView(depth, Some(&srv_depth), cpu(0));
        host.device.CreateUnorderedAccessView(&field, None, Some(&uav_field), cpu(1));
        list.ResourceBarrier(&[transition(&field, FIELD_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRoot32BitConstants(0, (size_of::<FieldCb>() / 4) as u32, (&raw const cb).cast(), 0);
        list.SetComputeRootDescriptorTable(1, gpu);
        list.SetPipelineState(&pass.pso);
        list.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        list.ResourceBarrier(&[transition(&field, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, FIELD_REST)]);
    }

    let tagged = FIELD_TAGGED.fetch_add(1, Ordering::Relaxed) + 1;
    let warped = FIELD_WARPED.fetch_add(u64::from(target.is_some()), Ordering::Relaxed) + u64::from(target.is_some());
    if pass.last_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(10)) {
        pass.last_log = Some(Instant::now());
        tracing::info!(
            fields = tagged,
            with_warp = warped,
            width = size[0],
            height = size[1],
            depth_format = depth_fmt.0,
            units = if mvec { "mvec" } else { "uv" },
            mvec_scale = format_args!("{} {}", mvec_scale[0], mvec_scale[1]),
            "frame warp: DLSS-G distortion field"
        );
    }
    Some(field)
}

// ============================================================================
// 5. A mirrored margin around the warp's inputs
// ============================================================================
//
// A warp moves the picture, and along the edges it moves away from there is no
// picture to take: `nvngx_latewarp.dll` repeats the edge line there, a strip of
// streaks a few pixels wide, mostly along the top and the bottom. Under frame
// generation each real frame has a different strip and DLSS-G smears between them.
//
// So the warp is given a picture and a depth with a mirrored margin around them,
// and cameras whose projections cover that wider picture; its output's middle is
// the frame. What the margin brings in is a reflection of the picture's own edge,
// not what is really there, and it has the edge's texture in place of streaks.

/// The margin on each side, in the output's pixels (`LARP_FRAME_WARP_EDGE_PAD`,
/// 0 for none; 96 by default).
fn edge_pad() -> u32 {
    static PAD: OnceLock<u32> = OnceLock::new();
    *PAD.get_or_init(|| {
        let pad = std::env::var("LARP_FRAME_WARP_EDGE_PAD")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(96, |v| v.min(256));
        // Whole 8x8 groups on each side.
        let pad = pad / 8 * 8;
        tracing::info!(pixels = pad, "frame warp: mirrored margin around the warp's inputs (LARP_FRAME_WARP_EDGE_PAD)");
        pad
    })
}

const PAD_HLSL: &str = r#"
cbuffer Cb : register(b0) {
    int2 g_src_size;
    int2 g_pad;
};
Texture2D<float4> g_src : register(t0);
RWTexture2D<float4> g_dst : register(u0);

int mirrored(int v, int n) {
    v = v < 0 ? -v - 1 : v;
    v = v >= n ? 2 * n - 1 - v : v;
    return clamp(v, 0, n - 1);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    int2 p = int2(id.xy) - g_pad;
    int2 s = int2(mirrored(p.x, g_src_size.x), mirrored(p.y, g_src_size.y));
    g_dst[id.xy] = g_src.Load(int3(s, 0));
}
"#;

const PAD_DEPTH_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;
const PAD_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// What the warp reads and writes in place of the frame's own textures.
struct Padded {
    color: ID3D12Resource,
    depth: ID3D12Resource,
    /// The warp's output, in `UNORDERED_ACCESS` at rest.
    out: ID3D12Resource,
    size: [u32; 2],
    depth_size: [u32; 2],
    pad: u32,
    /// The projections' scale on x and y: the frame's part of the wider picture.
    scale: [f64; 2],
}

struct PadState {
    pass: Option<FieldPass>,
    failed: bool,
    made: Option<Padded>,
    key: ([u32; 2], [u32; 2], DXGI_FORMAT, u32),
    /// Earlier sizes' textures: lists still in flight may read them.
    kept: Vec<ID3D12Resource>,
    said: bool,
}

// SAFETY: accessed strictly under the `pad_state` mutex.
unsafe impl Send for PadState {}

fn pad_state() -> &'static Mutex<PadState> {
    static STATE: OnceLock<Mutex<PadState>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(PadState {
            pass: None,
            failed: false,
            made: None,
            key: ([0; 2], [0; 2], DXGI_FORMAT_UNKNOWN, 0),
            kept: Vec::new(),
            said: false,
        })
    })
}

fn pad_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain UAV-capable default-heap texture creation.
    if let Err(e) = unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) } {
        tracing::warn!(error = %e, width = size[0], height = size[1], format = format.0, "frame warp: a margin texture was not made");
        return None;
    }
    made
}

/// The camera `view` with its projection over a picture `scale` times wider: what
/// was at the edge of the frame is at `scale` of the way to the wider picture's.
fn padded_view(view: &View, scale: [f64; 2]) -> View {
    let mut wide = *view;
    for r in 0..4 {
        wide.to_clip[r][0] *= scale[0];
        wide.to_clip[r][1] *= scale[1];
    }
    for c in 0..4 {
        wide.from_clip[0][c] /= scale[0];
        wide.from_clip[1][c] /= scale[1];
    }
    wide
}

/// Records on `list` the copies of the frame's picture and depth with a mirrored
/// margin, and gives what the warp is to read and write in their place. Both
/// sources are in `NON_PIXEL_SHADER_RESOURCE`, and so are the copies after.
/// `None` when there is no margin (the setting, or something of it was not made):
/// the warp then reads the frame's own textures, as it did.
fn record_padded_inputs(
    host: &Host,
    list: &ID3D12GraphicsCommandList,
    color: &ID3D12Resource,
    depth: &ID3D12Resource,
    out_size: [u32; 2],
    depth_size: [u32; 2],
    color_fmt: DXGI_FORMAT,
) -> Option<Padded> {
    let pad = edge_pad();
    if pad == 0 || out_size[0] == 0 || out_size[1] == 0 || depth_size[0] == 0 || depth_size[1] == 0 {
        return None;
    }
    let mut state = pad_state().lock().unwrap_or_else(|e| e.into_inner());
    if state.failed {
        return None;
    }
    if state.pass.is_none() {
        match FieldPass::new(&host.device, PAD_HLSL) {
            Ok(pass) => state.pass = Some(pass),
            Err(e) => {
                tracing::warn!(error = %e, "frame warp: the margin pass was not made; the warp reads the frame as it is");
                state.failed = true;
                return None;
            }
        }
    }
    let format = uav_compatible_format(color_fmt);
    let key = (out_size, depth_size, format, pad);
    if state.made.is_none() || state.key != key {
        if let Some(old) = state.made.take() {
            state.kept.extend([old.color, old.depth, old.out]);
        }
        // The depth's margin, the same part of its picture as the colour's of its own.
        let depth_pad = [
            (f64::from(pad) * f64::from(depth_size[0]) / f64::from(out_size[0])).round() as u32,
            (f64::from(pad) * f64::from(depth_size[1]) / f64::from(out_size[1])).round() as u32,
        ];
        let size = [out_size[0] + 2 * pad, out_size[1] + 2 * pad];
        let wide_depth = [depth_size[0] + 2 * depth_pad[0], depth_size[1] + 2 * depth_pad[1]];
        let made = (|| {
            Some(Padded {
                color: pad_texture(&host.device, size, format, PAD_REST)?,
                depth: pad_texture(&host.device, wide_depth, PAD_DEPTH_FORMAT, PAD_REST)?,
                out: pad_texture(&host.device, size, format, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?,
                size,
                depth_size: wide_depth,
                pad,
                scale: [
                    f64::from(out_size[0]) / f64::from(size[0]),
                    f64::from(out_size[1]) / f64::from(size[1]),
                ],
            })
        })();
        let Some(made) = made else {
            state.failed = true;
            return None;
        };
        state.made = Some(made);
        state.key = key;
        if !state.said {
            state.said = true;
            tracing::info!(
                pixels = pad,
                width = size[0],
                height = size[1],
                depth_width = wide_depth[0],
                depth_height = wide_depth[1],
                format = format.0,
                "frame warp: the warp reads a picture with a mirrored margin"
            );
        }
    }
    let state = &mut *state;
    let made = state.made.as_ref()?;
    let pass = state.pass.as_mut()?;
    let depth_pad = [(made.depth_size[0] - depth_size[0]) / 2, (made.depth_size[1] - depth_size[1]) / 2];
    // SAFETY: live textures.
    let depth_fmt = unsafe { depth.GetDesc() }.Format;
    let jobs: [(&ID3D12Resource, Option<DXGI_FORMAT>, &ID3D12Resource, DXGI_FORMAT, [u32; 2], [u32; 2], [u32; 2]); 2] = [
        (color, None, &made.color, format, out_size, [pad, pad], made.size),
        (depth, Some(field_depth_srv(depth_fmt)), &made.depth, PAD_DEPTH_FORMAT, depth_size, depth_pad, made.depth_size),
    ];
    // SAFETY: an open list of ours; live resources; descriptors of ring slots of our
    // own heap; each copy is left in its state of rest.
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        for (src, src_fmt, dst, dst_fmt, src_size, margin, dst_size) in jobs {
            let slot = pass.next_slot % FIELD_SLOTS;
            pass.next_slot = pass.next_slot.wrapping_add(1);
            let cpu = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu_base + ((slot * 2 + i) as usize) * (pass.step as usize) };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu_base + u64::from(slot * 2) * u64::from(pass.step) };
            let srv = src_fmt.map(|f| D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: f,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
            });
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: dst_fmt,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            host.device.CreateShaderResourceView(src, srv.as_ref().map(std::ptr::from_ref), cpu(0));
            host.device.CreateUnorderedAccessView(dst, None, Some(&uav), cpu(1));
            let cb: [i32; 4] = [src_size[0] as i32, src_size[1] as i32, margin[0] as i32, margin[1] as i32];
            list.ResourceBarrier(&[transition(dst, PAD_REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.SetComputeRoot32BitConstants(0, 4, cb.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, gpu);
            list.Dispatch(dst_size[0].div_ceil(8), dst_size[1].div_ceil(8), 1);
            list.ResourceBarrier(&[transition(dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, PAD_REST)]);
        }
    }
    Some(Padded {
        color: made.color.clone(),
        depth: made.depth.clone(),
        out: made.out.clone(),
        size: made.size,
        depth_size: made.depth_size,
        pad: made.pad,
        scale: made.scale,
    })
}

/// Records on `list` the copy of the padded warp's middle into `output`, which is
/// in `UNORDERED_ACCESS` before and after, as the padded output is.
fn record_padded_output(list: &ID3D12GraphicsCommandList, padded: &Padded, output: &ID3D12Resource, out_size: [u32; 2]) {
    let src_box = D3D12_BOX {
        left: padded.pad,
        top: padded.pad,
        front: 0,
        right: padded.pad + out_size[0],
        bottom: padded.pad + out_size[1],
        back: 1,
    };
    // SAFETY: an open list of ours; live textures in the states named; the copy
    // locations borrow them for the call alone.
    unsafe {
        list.ResourceBarrier(&[
            transition(&padded.out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST),
        ]);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(output),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&padded.out),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&dst, 0, 0, 0, &src, Some(&src_box));
        list.ResourceBarrier(&[
            transition(&padded.out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(output, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_view(pos: [f64; 3], yaw_right: f64, pitch_up: f64) -> View {
        let base = View {
            to_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [pos[0], pos[1], pos[2], 1.0],
            ],
            from_world: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [-pos[0], -pos[2], pos[1], 1.0],
            ],
            to_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.7777778, 0.0, 0.0],
                [0.0, 0.0, 0.0001, -1.0],
                [0.0, 0.0, 0.1, 0.0],
            ],
            from_clip: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5625, 0.0, 0.0],
                [0.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1.0, 0.001],
            ],
            near: 0.1,
            far: 1000.0,
            fov: 1.0,
            aspect: 16.0 / 9.0,
        };
        if yaw_right == 0.0 && pitch_up == 0.0 {
            base
        } else {
            build_target_view(&base, yaw_right, pitch_up)
        }
    }

    #[test]
    fn mode_parser_handles_reflex2_aliases_and_defaults_off() {
        assert_eq!(Mode::parse("off"), Some(Mode::Off));
        assert_eq!(Mode::parse("0"), Some(Mode::Off));
        assert_eq!(Mode::parse("default"), Some(Mode::Off));
        assert_eq!(Mode::parse("on"), Some(Mode::On));
        assert_eq!(Mode::parse("1"), Some(Mode::On));
        assert_eq!(Mode::parse("auto"), Some(Mode::On));
        assert_eq!(Mode::parse("nvidia"), Some(Mode::On));
        assert_eq!(Mode::parse("reflex2"), Some(Mode::On));
        assert_eq!(Mode::parse("bogus"), None);
    }

    #[test]
    fn axis_calibrator_learns_scale_and_gates_trust() {
        let mut cal = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        assert!(!cal.is_trusted());
        let true_scale = 0.0018_f64;
        for _ in 0..20 {
            cal.measure(20.0, 20.0 * true_scale);
        }
        assert!(cal.is_trusted());
        assert!((cal.per_unit() - true_scale).abs() < 1e-6);

        // Sudden unpredicted camera jump (cutscene / smoothing mismatch) cuts trust.
        for _ in 0..5 {
            cal.measure(20.0, 20.0 * true_scale * 2.5);
        }
        assert!(!cal.is_trusted());
    }

    #[test]
    fn target_view_rotation_matches_observed_delta() {
        let v0 = test_view([10.0, 20.0, 1.8], 0.0, 0.0);
        let v1 = build_target_view(&v0, 0.03, 0.015);
        let (dyaw, dpitch, pos_jump) = observed_camera_delta(&v0, &v1);
        assert!((dyaw - 0.03).abs() < 1e-5, "dyaw={dyaw}");
        assert!((dpitch - 0.015).abs() < 1e-5, "dpitch={dpitch}");
        assert!(pos_jump < 1e-9);
    }

    #[test]
    fn diagonal_turn_respects_radial_limit() {
        let limit = 1.9_f64.to_radians();
        let [x, y] = radial_clamp([0.2, -0.1], limit);
        assert!(x.hypot(y) < limit && x.hypot(y) > 0.95 * limit);
        assert!((x + 2.0 * y).abs() < 1e-10);
        assert_eq!(radial_clamp([f64::NAN, 0.0], limit), [0.0; 2]);
    }

    #[test]
    fn orbit_preserves_pivot_and_rejects_unrelated_translation() {
        let mut v = test_view([15.0, 10.0, 2.0], 0.0, 0.0);
        let mut orbit = Orbit::default();
        for _ in 0..12 {
            let next = orbit_view(&v, 0.01, 0.003, 3.0);
            for i in 0..3 {
                let pivot = |v: &View| v.to_world[3][i] - 3.0 * v.to_world[2][i];
                assert!((pivot(&v) - pivot(&next)).abs() < 1e-9);
                assert!((dot3(axis(&next, 3), axis(&next, i)) + next.from_world[3][i]).abs() < 1e-9);
            }
            orbit.observe(&v, &next, true);
            v = next;
        }
        assert!((orbit.effective() - 3.0).abs() < 1e-8);
        let mut bad = orbit_view(&v, 0.01, 0.0, 0.0);
        bad.to_world[3][2] += 0.5;
        for _ in 0..3 { orbit.observe(&v, &bad, true); }
        assert_eq!(orbit.effective(), 0.0);
        let far = orbit_view(&v, 0.2, 0.1, 5.5);
        assert!(observed_camera_delta(&v, &far).2 <= 0.050001);
    }

    #[test]
    fn steep_pitch_and_yaw_wrap_use_world_z() {
        let v = test_view([0.0; 3], 3.13, -1.16);
        let next = build_target_view(&v, 0.04, -0.01);
        let (yaw, pitch, _) = observed_camera_delta(&v, &next);
        assert!((yaw - 0.04).abs() < 1e-8 && (pitch + 0.01).abs() < 1e-8);
    }

    #[test]
    fn delayed_input_never_rewinds_past_the_consumed_packet() {
        let mut t = PoseTracker::new();
        t.push_mouse(10, 3, 5);
        t.consume_mouse(11);
        let base = t.consumed;
        t.push_mouse(12, 10, 20);
        t.push_mouse(13, 20, 30);
        assert_eq!(t.live_mouse_at(5, base), (3, 5));
        assert_eq!(t.live_mouse_at(12, base), (10, 20));
        assert_eq!(t.live_mouse_at(14, base), (20, 30));
        assert_eq!((t.consumed.mouse_x, t.consumed.mouse_y), (3, 5));
    }

    #[test]
    fn newer_view_consumes_its_input_once_and_cuts_clear_prediction() {
        let mut tracker = PoseTracker::new();
        let v = test_view([0.0; 3], 0.0, 0.0);
        let c = ConsumedInput { first: true, frame_ns: 10_000_000, mouse_ts: 9_000_000,
            scale: [0.001, -0.001], ..Default::default() };
        tracker.predict(&v, c, c.frame_ns, 0, false, [0.0; 2]);
        let c2 = ConsumedInput { frame_ns: 30_000_000, mouse_ts: 29_000_000, mouse_x: 10, ..c };
        let c3 = ConsumedInput { frame_ns: 50_000_000, mouse_ts: 49_000_000, mouse_x: 20, ..c };
        tracker.latest = Some((build_target_view(&v, 0.02, 0.0), c3));
        tracker.push_mouse(48_000_000, 20, 0);
        let pred = tracker.predict(&build_target_view(&v, 0.01, 0.0), c2, 51_000_000, 0, false, [0.0; 2]);
        assert!(pred.newer && (pred.raw[0] - 0.01).abs() < 1e-8);
        assert!(pred.turn[0] > 0.0 && pred.radius == 0.0);
        assert_eq!(tracker.predict(&v, c3, 52_000_000, 0, true, [0.0; 2]).turn, [0.0; 2]);
    }

    #[test]
    fn confidence_and_zoom_recalibrate_without_an_on_off_threshold() {
        let mut a = AxisCalibrator::new(6.0, 4000.0, 2e-5);
        a.observe_mouse(10.0, 0.01, 0.001, 0.0);
        assert!(a.weighted_scale() > 0.0 && a.weighted_scale() < 0.001);
        a.observe_mouse(10.0, -0.005, -0.0005, 0.001);
        assert!(a.weighted_scale() < 0.0 && a.weighted_scale() > -0.0005);
    }

    #[test]
    fn soft_clamp_stays_below_gather_threshold() {
        let lim = 1.9_f64.to_radians();
        assert!((soft_clamp(0.01, lim) - 0.01).abs() < 1e-9);
        assert!(soft_clamp(0.5, lim) < lim);
        assert!(soft_clamp(-0.5, lim) > -lim);
    }
}
