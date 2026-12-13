//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

pub mod mip_limits;

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
/// Final spin-wait margin before a frame-wait deadline (`1.5 ms`), absorbing
/// Windows `sleep()` timer overshoot (~0.5–1.5 ms) for smooth 30/40/60 FPS cap
/// frame pacing.
const SPIN_MARGIN: Duration = Duration::from_micros(1500);

/// Splits a wait duration into `(coarse_sleep, spin_tail)`: sleeps up to
/// [`SPIN_MARGIN`] before the deadline and spins the remaining tail.
fn sleep_spin_split(wait: Duration) -> (Duration, Duration) {
    if wait.is_zero() {
        return (Duration::ZERO, Duration::ZERO);
    }
    if wait > SPIN_MARGIN {
        (wait - SPIN_MARGIN, SPIN_MARGIN)
    } else {
        (Duration::ZERO, wait)
    }
}

/// Hybrid sleep + `SPIN_MARGIN` spin tail. Polls have no deadline.
fn sleep_then_spin(deadline: Option<Instant>) {
    let Some(deadline) = deadline else {
        return;
    };
    // Clock bookkeeping, tracing and a possible preemption already spent
    // part of the budget. Never restart that budget on the way to sleep.
    let (coarse, _) = sleep_spin_split(deadline.saturating_duration_since(Instant::now()));
    if !coarse.is_zero() {
        std::thread::sleep(coarse);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

struct Clock {
    start: Instant,
    /// Keep the title's interval to restore it after a live VRR, monitor
    /// or frame generation change.
    requested: Duration,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

// Change the cap and restart the clock under the same lock. A concurrent
// SetFrameIntervalX must not restore an interval chosen before an F10 edit.
#[derive(Default)]
struct FrameClock {
    timer: Option<Clock>,
    configured_fps: Option<u32>,
    live: Option<(Duration, u64)>,
    mip_sample: Option<mip_limits::Sample>,
}

static CLOCK: Mutex<FrameClock> = Mutex::new(FrameClock {
    timer: None,
    configured_fps: None,
    live: None,
    mip_sample: None,
});
static FRAME: AtomicU64 = AtomicU64::new(0);
// Port of LarpCity d61fde2856d0 / Zelbrad VIda-LARP 6426a77.
static LAST_BEGIN: Mutex<Option<Instant>> = Mutex::new(None);

pub(crate) fn even_pacing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_EVEN_PACING").as_deref().map(str::trim),
            Ok("0" | "off" | "OFF" | "false" | "FALSE")
        );
        if on {
            tracing::info!("even frame pacing enabled (LARP_EVEN_PACING=0 disables); FSR 2x uses GPU fence timing");
        }
        on
    })
}

fn paced_start(previous: Option<Instant>, interval: Duration, now: Instant) -> Instant {
    let target = previous.map_or(now, |t| t + interval);
    // Keep tiny wake-up errors off the next tick, but rebase on real stalls.
    if now.saturating_duration_since(target) < Duration::from_millis(2) { target } else { now }
}

/// Remember the effective setting at boot without starting the title's clock.
pub fn configure_fps(fps: Option<u32>) {
    clock().configured_fps = fps;
}

/// Apply a live F10 cap immediately, including the title's commit window.
pub fn apply_live_fps(fps: Option<u32>) {
    clock().apply(fps, None, current());
}

/// Returning to the title's own value still needs the brief commit
/// protection, but must not leave a configured cap behind.
pub fn restore_title_fps(fps: Option<u32>) {
    clock().apply(None, fps, current());
}

impl Clock {
    /// Preserve the time already spent on this tick when a frame
    /// generator pauses or resumes partway through a frame.
    fn retime(&mut self, now: Instant, interval: Duration) {
        if self.interval != interval {
            let elapsed = now.duration_since(self.start).as_nanos();
            let previous = self.interval.as_nanos().max(1);
            self.first += (elapsed / previous) as u64;
            self.start = now - Duration::from_nanos((elapsed % previous) as u64);
            self.interval = interval;
        }
    }
}

impl FrameClock {
    fn apply(&mut self, configured: Option<u32>, title: Option<u32>, frame: u64) {
        self.configured_fps = configured;
        let Some(fps) = configured.or(title).filter(|&f| f > 0) else {
            self.live = None;
            return;
        };
        let us = (1_000_000u64 + u64::from(fps) / 2) / u64::from(fps);
        let interval = Duration::from_micros(us);
        // The title reads the previous value just before committing the
        // changed settings block. Absorb stale requests for four frames (#219).
        self.live = Some((interval, frame.saturating_add(4)));
        self.restart(interval);
        tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
    }

    fn restart(&mut self, requested: Duration) {
        // A new interval starts from now, after the last tick handed out.
        let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
        self.timer = Some(Clock {
            start: Instant::now(),
            requested,
            interval: crate::display_sync::interval(requested),
            first,
        });
    }

    fn effective_interval_us(&self, asked_us: u32, frame: u64) -> Duration {
        if let Some((interval, until)) = self.live && frame <= until {
            return interval;
        }
        // Adapted from @Anon0ne's #1073. Series S can request 60 Hz for a
        // configured 40 FPS at boot and on later display commits (#1023).
        match asked_us {
            16_667 if self.configured_fps == Some(40) => Duration::from_micros(25_000),
            0 => SIXTIETH,
            us => Duration::from_micros(u64::from(us)),
        }
    }
}

fn clock() -> std::sync::MutexGuard<'static, FrameClock> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = {
        let mut clock = clock();
        let interval = clock.effective_interval_us(length, current());
        clock.restart(interval);
        interval
    };
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    S_OK
}

// The title can request 16,667 us even with a higher frame_rate override.
// Measure host headroom without changing its settings or simulation step.
// Only full waits are synthetic. Polls keep their original timeout and
// TOKEN_ON_TIMEOUT behavior, and a successful wait still consumes one tick.
#[cfg(feature = "replay")]
fn diagnostic_wait(unpaced: bool, blocking: bool, wait: Duration) -> Duration {
    if unpaced && blocking { Duration::ZERO } else { wait }
}

#[cfg(feature = "replay")]
fn unpaced() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let active = std::env::var("LARP_REPLAY_UNPACED").as_deref() == Ok("1");
        if active {
            tracing::warn!("CPU diagnostic: bypassing blocking frame-event waits, title simulation unchanged");
        }
        active
    })
}
/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

struct Tick {
    number: u64,
    sampled: Instant,
    wait: Duration,
    interval: Duration,
}

impl Tick {
    fn deadline(&self, limit: Duration) -> Option<Instant> {
        let wait = self.wait.min(limit);
        if wait.is_zero() { None } else { self.sampled.checked_add(wait) }
    }
}

impl Clock {
    /// An event happens once per tick. Even a slightly early wake must
    /// not let the next wait consume the same tick.
    fn next(&self, now: Instant, last: u64) -> Tick {
        let elapsed = now.duration_since(self.start).as_nanos();
        let interval = self.interval.as_nanos().max(1);
        let number = (self.first + (elapsed / interval + 1) as u64).max(last + 1);
        let at = u128::from(number - self.first) * interval;
        Tick {
            number,
            sampled: now,
            wait: Duration::from_nanos((at - elapsed) as u64),
            interval: self.interval,
        }
    }
}

fn next_tick(kind: u32) -> Tick {
    let mut clock = clock();
    let now = Instant::now();
    let c = clock.timer.get_or_insert_with(|| Clock {
        start: now,
        requested: SIXTIETH,
        interval: SIXTIETH,
        first: 0,
    });
    c.retime(now, crate::display_sync::interval(c.requested));
    c.next(now, last(kind).load(Ordering::Relaxed))
}

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let mut tick = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A poll: its time is up before the clock's next tick can come.
    let poll = limit < tick.interval;
    let _timed = crate::framewaits::call(if poll {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (one run: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    let even = origin && even_pacing() && !poll;
    if even {
        let last = *LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
        tick.wait = paced_start(last, tick.interval, tick.sampled).saturating_duration_since(tick.sampled);
    } else if limit >= tick.wait
        && tick.number > last(kind).load(Ordering::Relaxed) + 1
    {
        tick.number -= 1;
        tick.wait = Duration::ZERO;
    }
    #[cfg(feature = "replay")]
    {
        tick.wait = diagnostic_wait(unpaced(), !poll, tick.wait);
    }
    let wait_us = tick.wait.min(limit).as_micros() as u64;
    crate::framewaits::slept(wait_us);
    crate::host::note_hitch_us(crate::host::HITCH_FRAME_WAIT, wait_us);
    sleep_then_spin(tick.deadline(limit));
    let hr = if tick.wait > limit {
        TIMEOUT
    } else {
        last(kind).fetch_max(tick.number, Ordering::Relaxed);
        if even {
            let mut last = LAST_BEGIN.lock().unwrap_or_else(|e| e.into_inner());
            *last = Some(paced_start(*last, tick.interval, Instant::now()));
        }
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait_us);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        mip_limits::frame();
        crate::stall::start();
        crate::reflex::submit_begin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick = tick.number,
        wait_us = tick.wait.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "replay")]
    #[test]
    fn unpaced_probe_leaves_poll_timeouts_and_normal_waits_alone() {
        for wait in [Duration::ZERO, Duration::from_nanos(100), SIXTIETH, Duration::from_secs(2)] {
            assert_eq!(diagnostic_wait(false, false, wait), wait);
            assert_eq!(diagnostic_wait(false, true, wait), wait);
            assert_eq!(diagnostic_wait(true, false, wait), wait);
            assert_eq!(diagnostic_wait(true, true, wait), Duration::ZERO);
        }
    }

    #[test]
    fn late_origin_resets_deadline_without_a_short_catchup_frame() {
        let t = Instant::now();
        let late = t + Duration::from_millis(24);
        assert_eq!(paced_start(None, SIXTIETH, t), t);
        assert_eq!(paced_start(Some(t), SIXTIETH, t + Duration::from_millis(17)), t + SIXTIETH);
        assert_eq!(paced_start(Some(t), SIXTIETH, late), late);
        assert_eq!(paced_start(Some(late), SIXTIETH, late), late + SIXTIETH);
    }

    #[test]
    fn changing_the_display_cap_keeps_ticks_and_the_time_already_spent() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        let mut clock = Clock { start, requested: ms(10), interval: ms(10), first: 12 };
        clock.retime(start + ms(34), ms(20));
        assert_eq!((clock.first, clock.start), (15, start + ms(30)));
        clock.retime(start + ms(55), clock.requested);
        assert_eq!((clock.first, clock.start), (16, start + ms(50)));
        assert_eq!(clock.interval, ms(10));
        clock.retime(start + ms(80), clock.requested);
        assert_eq!((clock.first, clock.start), (16, start + ms(50)));
    }

    #[test]
    fn sleep_spin_split_keeps_zero_overhead_and_caps_spin_tail_at_1500us() {
        assert_eq!(sleep_spin_split(Duration::ZERO), (Duration::ZERO, Duration::ZERO));
        assert_eq!(
            sleep_spin_split(Duration::from_micros(500)),
            (Duration::ZERO, Duration::from_micros(500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1500)),
            (Duration::ZERO, Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(Duration::from_micros(1501)),
            (Duration::from_micros(1), Duration::from_micros(1500))
        );
        assert_eq!(
            sleep_spin_split(SIXTIETH),
            (Duration::from_micros(16_667 - 1500), Duration::from_micros(1500))
        );

        let t0 = Instant::now();
        sleep_then_spin(None);
        assert!(t0.elapsed() < Duration::from_millis(5));
    }

    #[test]
    fn tick_and_timeout_deadlines_share_the_original_clock_sample() {
        let start = Instant::now();
        let ms = Duration::from_millis;
        let clock = Clock { start, requested: ms(5), interval: ms(10), first: 42 };
        let tick = clock.next(start + ms(13), 43);
        assert_eq!(tick.number, 44);
        assert_eq!(tick.interval, ms(10));
        let resumed = start + ms(17);
        let remaining = |limit| tick.deadline(limit).unwrap().saturating_duration_since(resumed);
        assert_eq!(remaining(ms(100)), ms(3));
        assert_eq!(remaining(ms(5)), ms(1));
        assert_eq!(remaining(ms(2)), Duration::ZERO);
        assert_eq!(tick.deadline(ms(0)), None);
        assert_eq!(Tick { wait: Duration::MAX, ..tick }.deadline(Duration::MAX), None);
        let early = clock.next(start + ms(19), 44);
        assert_eq!((early.number, early.wait), (45, ms(11)));
    }

    #[test]
    fn live_fps_override_absorbs_stale_title_set_interval_during_commit() {
        let mut clock = FrameClock::default();
        clock.apply(Some(60), None, 100);
        assert_eq!(clock.effective_interval_us(33_333, 100), SIXTIETH);
        clock.apply(Some(30), None, 100);
        assert_eq!(clock.effective_interval_us(16_667, 104), Duration::from_micros(33_333));
        assert_eq!(clock.effective_interval_us(25_000, 105), Duration::from_millis(25));
    }

    #[test]
    fn configured_40_corrects_only_the_reported_interval_at_boot_and_later() {
        let clock = FrameClock { configured_fps: Some(40), ..Default::default() };
        assert!(clock.timer.is_none());
        assert_eq!(clock.effective_interval_us(16_667, 0), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(0, 1), SIXTIETH);
        for us in [8_333, 16_666, 20_000, 25_000, 33_333, 50_000] {
            assert_eq!(clock.effective_interval_us(us, 100), Duration::from_micros(u64::from(us)));
        }
        assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
        for configured_fps in [None, Some(0), Some(20), Some(30), Some(45), Some(60)] {
            let clock = FrameClock { configured_fps, ..Default::default() };
            assert_eq!(clock.effective_interval_us(16_667, 0), SIXTIETH);
        }
    }

    #[test]
    fn live_40_survives_display_commits_until_changed_or_cleared() {
        let mut clock = FrameClock::default();
        clock.apply(Some(40), None, 100);
        assert_eq!(clock.timer.as_ref().unwrap().interval, Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(33_333, 104), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(33_333, 105), Duration::from_micros(33_333));
        assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
        clock.apply(Some(60), None, 201);
        assert_eq!(clock.effective_interval_us(25_000, 201), SIXTIETH);
        assert_eq!(clock.effective_interval_us(16_667, 300), SIXTIETH);
        clock.apply(Some(40), None, 301);
        clock.apply(None, None, 302);
        assert_eq!(clock.effective_interval_us(16_667, 302), SIXTIETH);
        clock.apply(Some(40), None, 303);
        clock.apply(None, Some(40), 304);
        assert_eq!(clock.effective_interval_us(16_667, 304), Duration::from_millis(25));
        assert_eq!(clock.effective_interval_us(16_667, 309), SIXTIETH);
    }
}
