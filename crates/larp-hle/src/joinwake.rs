//! `LARP_JOIN_WAKE=0|off|report|1|on|all` (opt-in, default off): when the
//! title's main thread enters a task-graph join (`TaskGraph_WaitAndReset`,
//! title+0x5098940) with the graph not done, job workers sleeping while work
//! sits queued in pools 0 and 1 are woken by the title's own wake loop
//! (`Job_PoolWakeWorkers`, title+0x4da4240), instead of waiting for whatever
//! next signals them.
//!
//! Ported from MrEikka/jaxe & VictoryX-dev/Revive#106 (GPL-3.0-or-later).

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize};
use std::time::Duration;

use larp_loader::callhook::{self, Regs};

/// The one build whose prologues these are.
const KNOWN_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const WAIT_RESET: usize = 0x0509_8940;
const WAIT_RESET_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x20];
/// `Job_PoolWakeWorkers` (rcx = pool, edx = workers asked for, busy ones
/// included), verified by build hash + entry prologue.
const WAKE_WORKERS: usize = 0x04da_4240;
const WAKE_PROLOGUE: [u8; 10] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x20];
const CREATE_POOL: usize = 0x0582_cab0;
const CREATE_POOL_PROLOGUE: [u8; 7] = [0x89, 0xc8, 0x49, 0x89, 0xd0, 0x89, 0xca];
const QUEUE_EMPTY: usize = 0x04d9_da50;
const QUEUE_EMPTY_PROLOGUE: [u8; 7] = [0x8b, 0x01, 0x8b, 0x49, 0x04, 0x39, 0xc8];
const POOLS: usize = 0x071b_fd00;
const POOL_STRIDE: usize = 0x40;
const MAIN_JOIN_RET: u64 = 0x0067_b779;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off = 0,
    Report = 1,
    Queued = 2,
    All = 3,
}

static MODE: AtomicU32 = AtomicU32::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);
static MAIN_TID: AtomicU32 = AtomicU32::new(0);

static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn mode() -> Mode {
    match MODE.load(Relaxed) {
        1 => Mode::Report,
        2 => Mode::Queued,
        3 => Mode::All,
        _ => Mode::Off,
    }
}

fn parse_mode(raw: Option<&str>) -> Result<Mode, String> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("0" | "off" | "false" | "no") => Ok(Mode::Off),
        Some("report") => Ok(Mode::Report),
        Some("1" | "on" | "true" | "yes") => Ok(Mode::Queued),
        Some("all") => Ok(Mode::All),
        Some(other) => Err(other.to_owned()),
    }
}

fn pool(i: usize) -> Option<(u32, u32, u32)> {
    let p = BASE.load(Relaxed) + POOLS + i * POOL_STRIDE;
    // SAFETY: the pool objects are in the image's data (layout checked at
    // install); the arrays they point to are made once at start and kept.
    unsafe {
        let workers = (p as *const usize).read_volatile();
        let queues = ((p + 8) as *const usize).read_volatile();
        let index = ((p + 0x10) as *const u32).read_volatile();
        let n = ((p + 0x14) as *const u32).read_volatile();
        let levels = ((p + 0x18) as *const i32).read_volatile();
        if workers == 0 || queues == 0 || index as usize != i || !(1..=64).contains(&n) || !(0..16).contains(&levels) {
            return None;
        }
        let busy = (0..n as usize).map(|k| ((workers + k * 0x40 + 0x10) as *const u32).read_volatile().min(1)).sum();
        let queued = (0..=levels as usize)
            .map(|l| {
                let q = queues + l * 0x6008;
                let (push, pop) = ((q as *const u32).read_volatile(), ((q + 4) as *const u32).read_volatile());
                push.wrapping_sub(pop)
            })
            .filter(|&d| d <= 2048)
            .sum();
        Some((n, busy, queued))
    }
}

unsafe extern "C" fn entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers.
    let (graph, ret) = unsafe { ((*regs).rcx, (*regs).ret) };
    if graph == 0 {
        return;
    }
    // SAFETY: a plain query.
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let main = MAIN_TID.load(Relaxed);
    if main == 0 {
        if ret.wrapping_sub(BASE.load(Relaxed) as u64) != MAIN_JOIN_RET {
            return;
        }
        MAIN_TID.store(tid, Relaxed);
    } else if main != tid {
        return;
    }
    // SAFETY: the graph the title is about to read +0x48 of; +0xb0 is in the same object.
    let (count, nodes) = unsafe {
        (
            ((graph + 0x48) as *const u32).read_volatile(),
            ((graph + 0xb0) as *const u32).read_volatile(),
        )
    };
    if count == 0 || nodes == 0 {
        return;
    }
    COUNTS[0].fetch_add(1, Relaxed);
    let m = mode();
    let mut helped = false;
    for i in 0..2 {
        let Some((n, busy, queued)) = pool(i) else { continue };
        if queued > 0 && busy < n {
            helped = true;
        }
        let ask = if m == Mode::All { n } else { (busy + queued).min(n) };
        if matches!(m, Mode::Queued | Mode::All) && ask > busy {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(u64::from(ask - busy), Relaxed);
            type Wake = unsafe extern "C" fn(u64, u32);
            // SAFETY: the wake loop compared whole at install; the pool was just read as made.
            unsafe {
                let wake: Wake = std::mem::transmute::<usize, Wake>(BASE.load(Relaxed) + WAKE_WORKERS);
                wake((BASE.load(Relaxed) + POOLS + i * POOL_STRIDE) as u64, ask);
            }
        }
    }
    if helped {
        COUNTS[1].fetch_add(1, Relaxed);
    }
}

/// Places the join-entry hook for `LARP_JOIN_WAKE` (opt-in, default off) if
/// enabled and the build hash & function prologues match.
///
/// # Safety
/// `base` is the mapped title image and no title code runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    let raw = std::env::var("LARP_JOIN_WAKE").ok();
    let m = match parse_mode(raw.as_deref()) {
        Ok(Mode::Off) => return,
        Ok(m) => m,
        Err(other) => {
            tracing::warn!("join wake (LARP_JOIN_WAKE={other}): not 0, report, 1 or all; nothing placed");
            return;
        }
    };
    let refused = |why: String| tracing::warn!("join wake (LARP_JOIN_WAKE): refused: {why}; nothing placed");
    if !blake3_hex.eq_ignore_ascii_case(KNOWN_BLAKE3) {
        return refused(format!("the image {blake3_hex} is not the known build"));
    }
    let checks: [(&str, usize, &[u8]); 3] = [
        ("the pool maker", CREATE_POOL, &CREATE_POOL_PROLOGUE),
        ("the queue-empty test", QUEUE_EMPTY, &QUEUE_EMPTY_PROLOGUE),
        ("the wake loop", WAKE_WORKERS, &WAKE_PROLOGUE),
    ];
    for (what, off, want) in checks {
        // SAFETY: inside the mapped image (the caller's promise).
        let found = unsafe { std::slice::from_raw_parts((base + off) as *const u8, want.len()) };
        if found != want {
            return refused(format!("{what} at title+{off:#x} is not the known prologue"));
        }
    }
    BASE.store(base, Relaxed);
    // SAFETY: `WAIT_RESET` is a function entry (`rsp ≡ 8 mod 16`); hook_entry verifies prologue bytes.
    if let Err(e) = unsafe { callhook::hook_entry(base + WAIT_RESET, &WAIT_RESET_PROLOGUE, entered) } {
        return refused(format!("the join's entry not hooked ({e})"));
    }
    MODE.store(m as u32, Relaxed);
    tracing::info!(
        mode = match m {
            Mode::Report => "report",
            Mode::Queued => "1",
            _ => "all",
        },
        "join wake (LARP_JOIN_WAKE): placed at the title's task-graph join (0 disables)"
    );
    if m == Mode::Report {
        let _ = std::thread::Builder::new().name("larp-join-wake".into()).spawn(|| {
            let mut before = [0u64; 4];
            loop {
                std::thread::sleep(Duration::from_secs(5));
                let now: [u64; 4] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
                let d: [u64; 4] = std::array::from_fn(|i| now[i].wrapping_sub(before[i]));
                before = now;
                tracing::info!(
                    "join wake: main-thread joins with the graph not done {} (work queued while a worker slept in {}); wake calls {}, workers asked {}",
                    d[0],
                    d[1],
                    d[2],
                    d[3],
                );
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{Mode, parse_mode};

    #[test]
    fn join_wake_defaults_off_and_honors_overrides() {
        assert_eq!(parse_mode(None), Ok(Mode::Off));
        assert_eq!(parse_mode(Some("")), Ok(Mode::Off));
        assert_eq!(parse_mode(Some("0")), Ok(Mode::Off));
        assert_eq!(parse_mode(Some("off")), Ok(Mode::Off));
        assert_eq!(parse_mode(Some("1")), Ok(Mode::Queued));
        assert_eq!(parse_mode(Some("all")), Ok(Mode::All));
        assert_eq!(parse_mode(Some("report")), Ok(Mode::Report));
        assert!(parse_mode(Some("bogus")).is_err());
    }
}
