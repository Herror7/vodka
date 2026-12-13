//! DXGI flip presentation, shared by the title and the frame generators.
//! The swap chain must allow tearing for VRR, but only an interval-zero
//! Present can opt in. DXGI cannot tell us if the driver enabled FreeSync
//! or G-SYNC on this monitor.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::Relaxed};
use std::time::Duration;
use windows::Win32::Graphics::Dxgi::{DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Default,
    Vrr,
    Vsync,
    Tearing,
}

static ASKED: AtomicU8 = AtomicU8::new(Mode::Default as u8);
// Publish support and refresh together on monitor changes. Zero means
// protected presentation only, one means allowed but refresh unknown.
static OUTPUT: AtomicU32 = AtomicU32::new(0);
static EXTRA: AtomicU32 = AtomicU32::new(0);
static LAST_REPORT: AtomicU32 = AtomicU32::new(0);

pub fn ask(mode: Mode) {
    ASKED.store(mode as u8, Relaxed);
}

fn requested() -> Mode {
    // Keep the command-line override for existing scripts.
    static VSYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *VSYNC.get_or_init(|| {
        std::env::var("LARP_VSYNC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    }) {
        return Mode::Vsync;
    }
    match ASKED.load(Relaxed) {
        1 => Mode::Vrr,
        2 => Mode::Vsync,
        3 => Mode::Tearing,
        _ => Mode::Default,
    }
}

pub(crate) fn vsync_requested() -> bool {
    requested() == Mode::Vsync
}

/// Update only on creation, resize or a window/display change. No
/// enumeration, driver calls or allocations in the frame clock.
pub(crate) fn output(can_tear: bool, hz: u32) {
    OUTPUT.store(if can_tear { hz.max(1) } else { 0 }, Relaxed);
}

// Leave room for timing jitter and fractional desktop modes (e.g. 59.94 Hz).
fn ceiling(hz: u32) -> Option<u32> {
    (24..=1000).contains(&hz).then(|| hz - 3)
}

fn resolve(mode: Mode, can_tear: bool, hz: u32, vsync_blocked: bool) -> Mode {
    match mode {
        Mode::Vrr if !can_tear || ceiling(hz).is_none() => Mode::Default,
        Mode::Tearing if !can_tear => Mode::Default,
        Mode::Vsync if vsync_blocked => Mode::Default,
        _ => mode,
    }
}

fn effective(mode: Mode, hz: u32) -> Mode {
    let blocked = mode == Mode::Vsync
        && crate::streamline::active()
        && crate::dlssfg::dlss_wanted()
        && crate::streamline::dlssg_vsync_supported() == Some(false);
    if blocked {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                "VSync: unavailable with DLSS-G on this driver/display, using interval 0 without tearing"
            );
        }
    }
    resolve(mode, hz != 0, hz, blocked)
}

impl Mode {
    fn params(self) -> (u32, DXGI_PRESENT) {
        match self {
            Self::Vrr | Self::Tearing => (0, DXGI_PRESENT_ALLOW_TEARING),
            Self::Vsync => (1, DXGI_PRESENT(0)),
            Self::Default => (0, DXGI_PRESENT(0)),
        }
    }
}

pub(crate) fn present_params() -> (u32, DXGI_PRESENT) {
    effective(requested(), OUTPUT.load(Relaxed)).params()
}

/// A generator can remain configured while paused (menus, missing
/// inputs, focus changes). Only budget pictures it actually produces.
pub(crate) fn generated(extra: u32) {
    let extra = extra.min(3);
    LAST_REPORT.store(extra, Relaxed);
    EXTRA.store(extra, Relaxed);
}

/// SDK counters cover individual presents. A single missing picture
/// shouldn't raise the render cap for one tick. Take the larger of the
/// last two reports, reacting immediately to an increase. Explicit mode
/// changes and pauses bypass this filter through `generated`.
pub(crate) fn reported(extra: u32) {
    EXTRA.store(report_budget(&LAST_REPORT, extra), Relaxed);
}

fn report_budget(previous: &AtomicU32, extra: u32) -> u32 {
    let extra = extra.min(3);
    extra.max(previous.swap(extra, Relaxed))
}

fn limited_interval(requested: Duration, fps: u32, multiplier: u32) -> Duration {
    let ns = (1_000_000_000 * u64::from(multiplier)).div_ceil(u64::from(fps));
    requested.max(Duration::from_nanos(ns))
}

/// Pace the title once per real frame. Generated pictures share its
/// budget. Don't sleep a second time on the presenting or input thread.
pub(crate) fn interval(title: Duration) -> Duration {
    paced(title, EXTRA.load(Relaxed) + 1)
}

fn paced(step: Duration, multiplier: u32) -> Duration {
    if requested() == Mode::Vrr
        && let Some(fps) = ceiling(OUTPUT.load(Relaxed))
    {
        return limited_interval(step, fps, multiplier);
    }
    step
}

/// The local generator smooths its estimate of the real frame interval.
/// During a transition that estimate can still be shorter than the VRR
/// budget. Space its queued pictures without another wait on the title.
pub(crate) fn picture_step(estimate: Duration, pictures: u32) -> Duration {
    paced(estimate / pictures, 1)
}

pub(crate) fn panel_label() -> String {
    let hz = OUTPUT.load(Relaxed);
    let mode = requested();
    match effective(mode, hz) {
        Mode::Vrr => format!("VRR limit {} fps", ceiling(hz).unwrap()),
        Mode::Vsync => "VSync".into(),
        Mode::Tearing => "Tearing allowed".into(),
        Mode::Default if mode != Mode::Default => "No tearing (fallback)".into(),
        Mode::Default => "No tearing".into(),
    }
}

/// F10 describes the requested presentation path, never claims to know
/// whether the monitor is actually varying its refresh.
pub fn status() -> String {
    let hz = OUTPUT.load(Relaxed);
    let mode = requested();
    match effective(mode, hz) {
        Mode::Vrr => {
            let fps = ceiling(hz).unwrap();
            let multiplier = EXTRA.load(Relaxed) + 1;
            let base = f64::from(fps) / f64::from(multiplier);
            format!("VRR requested, {hz} Hz, limit {base:.2} fps x {multiplier} = {fps} fps")
        }
        Mode::Vsync => "VSync, interval 1".into(),
        Mode::Tearing => "Tearing allowed, no VRR cap".into(),
        Mode::Default if mode == Mode::Vsync => {
            "VSync unavailable with DLSS-G, using no tearing".into()
        }
        Mode::Default if mode == Mode::Vrr && hz != 0 => "Refresh unknown, using no tearing".into(),
        Mode::Default if mode != Mode::Default => {
            "Unavailable on this output, using no tearing".into()
        }
        Mode::Default => "No tearing, interval 0".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_explicit_interval_zero_modes_may_tear() {
        for allow in [true, false] {
            for hz in [0, 1, 60, 144, u32::MAX] {
                for blocked in [true, false] {
                    let params = |mode| resolve(mode, allow, hz, blocked).params();
                    let safe = (0, DXGI_PRESENT(0));
                    let immediate = (0, DXGI_PRESENT_ALLOW_TEARING);
                    assert_eq!(params(Mode::Default), safe);
                    assert_eq!(params(Mode::Vsync), (u32::from(!blocked), DXGI_PRESENT(0)));
                    assert_eq!(params(Mode::Tearing), if allow { immediate } else { safe });
                    assert_eq!(
                        params(Mode::Vrr),
                        if allow && matches!(hz, 60 | 144) {
                            immediate
                        } else {
                            safe
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn isolated_misses_do_not_oscillate_the_vrr_budget() {
        let last = AtomicU32::new(0);
        let samples = [0, 1, 0, 1, 3, 2, 2, 0, 0, 1, u32::MAX];
        assert_eq!(
            samples.map(|extra| report_budget(&last, extra)),
            [0, 1, 1, 1, 3, 3, 2, 2, 0, 1, 3]
        );
    }

    #[test]
    fn vrr_budget_counts_generated_frames_and_preserves_lower_caps() {
        let title = Duration::from_micros(16_667);
        for (hz, fps) in [(60, 57), (120, 117), (144, 141), (240, 237)] {
            assert_eq!(ceiling(hz), Some(fps));
            for multiplier in 1..=4 {
                let step = limited_interval(title, fps, multiplier);
                assert!(step >= title);
                assert!(
                    step.as_nanos() * u128::from(fps) >= 1_000_000_000 * u128::from(multiplier)
                );
                if 60 * multiplier <= fps {
                    assert_eq!(step, title);
                }
            }
        }
        assert_eq!(
            limited_interval(title, 117, 2),
            Duration::from_nanos(17_094_018)
        );
    }
}
