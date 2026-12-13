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
static CAN_TEAR: AtomicBool = AtomicBool::new(false);
static HZ: AtomicU32 = AtomicU32::new(0);
static EXTRA: AtomicU32 = AtomicU32::new(0);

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
    HZ.store(hz, Relaxed);
    CAN_TEAR.store(can_tear, Relaxed);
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
    resolve(mode, CAN_TEAR.load(Relaxed), hz, blocked)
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
    effective(requested(), HZ.load(Relaxed)).params()
}

/// A generator can remain configured while paused (menus, missing
/// inputs, focus changes). Only budget pictures it actually produces.
pub(crate) fn generated(extra: u32) {
    // The supported generators output at most four pictures per frame.
    EXTRA.store(extra.min(3), Relaxed);
}

fn limited_interval(requested: Duration, fps: u32, multiplier: u32) -> Duration {
    let ns = (1_000_000_000 * u64::from(multiplier)).div_ceil(u64::from(fps));
    requested.max(Duration::from_nanos(ns))
}

/// Pace the title once per real frame. Generated pictures share its
/// budget. Don't sleep a second time on the presenting or input thread.
pub(crate) fn interval(title: Duration) -> Duration {
    if requested() == Mode::Vrr
        && CAN_TEAR.load(Relaxed)
        && let Some(fps) = ceiling(HZ.load(Relaxed))
    {
        return limited_interval(title, fps, EXTRA.load(Relaxed) + 1);
    }
    title
}

/// F10 describes the requested presentation path, never claims to know
/// whether the monitor is actually varying its refresh.
pub fn status() -> String {
    let hz = HZ.load(Relaxed);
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
