//! Host pipelines are made by workers, from the start on: every pipeline
//! the list of an earlier run names ([`listed`], `super::created`) and
//! every one the title creates is queued at once. Startup workers continue
//! until the queue drains ([`startup_active`]), with the count
//! across the top of the picture ([`progress`]). Translating a shader and
//! the host driver's compile take from milliseconds to seconds each, and
//! the title draws with any of its 84,000 pipelines with no word before:
//! made at the first draw, each held the title's thread for its making
//! (one run: 1,050 first uses in 19 minutes of driving, 809 made by
//! title threads).
//!
//! A draw or dispatch whose pipeline is still not made (a first run has no
//! list, and the title creates its second batch 23 s before its world)
//! asks for it ahead of the queue and waits ([`ready`]).
//!
//! A graphics pipeline made before any draw asked for it is released as
//! soon as it is made ([`Pending::make`]): what its making leaves is its
//! cached blob on disk (`super::blobs`), compiled if the host had none or
//! refused the one it had, and the first draw with it makes it again from
//! that blob, in milliseconds, on the thread that asks ([`claim`]). Kept
//! alive, each of the 95,000 held its own cache of the driver's code and
//! its SPIR-V in the host's memory for the whole run (11.7 GB resident in
//! one run, the size of the blobs on disk), for the few thousand a
//! session draws with.
//!
//! A compute pipeline is kept from its making on, as the title holds its
//! own: it creates each of its few thousand before its world. They are the
//! slowest to make again from a blob, a thread that dispatches with one not
//! made makes it itself, and a dispatch dropped meanwhile loses what later
//! passes and frames read ([`Pending::lasting`]).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod prebind;

/// Startup preload priority tiers for graphics pipelines kept resident in RAM.
const TIER_NONE: u8 = 0;
/// Previously drawn in an earlier session (`drawn-pipelines.txt`), bake, or cull.
const TIER_DRAWN: u8 = 1;
/// Depth-only shadow casters (`graphics_no_depth` with `NumRenderTargets == 0`).
const TIER_NO_DEPTH_SHADOW: u8 = 2;
/// Remaining non-depth-tested graphics pipelines (lighting, post-FX, UI, decals).
const TIER_NO_DEPTH_OTHER: u8 = 3;

/// `LARP_PRELOAD_NO_DEPTH` policy for keeping non-async graphics pipelines
/// resident in RAM during startup to eliminate mid-gameplay draw stalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreloadNoDepthMode {
    /// Default on native Windows: preload previously drawn/bake/cull pipelines
    /// plus all `rts == 0` depth-only shadow-caster `graphics_no_depth` PSOs
    /// (~18k PSOs, ~15 s startup, ~600 MB RAM), stopping unseen preloads if
    /// RAM/commit headroom drops below the safety floor.
    Auto,
    /// Preload `drawn` + all `graphics_no_depth` (~73k PSOs, ~2 min startup)
    /// guarded by the 4 GiB RAM floor (`force` lowers floor to 1.5 GiB).
    All,
    /// Preload `drawn` + all `graphics_no_depth` down to an emergency 1.5 GiB floor.
    Force,
    /// Preload only previously drawn, bake, and cull pipelines (default on Wine).
    Drawn,
    /// Legacy behavior: only compute pipelines stay resident at startup.
    Off,
}

fn parse_preload_no_depth_mode(val: Option<&str>, on_wine: bool) -> PreloadNoDepthMode {
    let default = if on_wine {
        PreloadNoDepthMode::Drawn
    } else {
        PreloadNoDepthMode::Auto
    };
    let Some(raw) = val else {
        return default;
    };
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return default;
    }
    match s.as_str() {
        "auto" | "1" | "on" | "true" | "yes" | "shadows" | "shadow" | "rts0" => {
            PreloadNoDepthMode::Auto
        }
        "all" => PreloadNoDepthMode::All,
        "force" => PreloadNoDepthMode::Force,
        "drawn" | "used" => PreloadNoDepthMode::Drawn,
        "0" | "off" | "false" | "no" => PreloadNoDepthMode::Off,
        _ => {
            tracing::warn!(
                value = raw,
                "LARP_PRELOAD_NO_DEPTH: unrecognized value (expected auto, shadows, all, force, drawn, or off); using default"
            );
            default
        }
    }
}

fn preload_no_depth_mode() -> PreloadNoDepthMode {
    static MODE: OnceLock<PreloadNoDepthMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("LARP_PRELOAD_NO_DEPTH").ok();
        let mode = parse_preload_no_depth_mode(env.as_deref(), crate::host::on_wine());
        tracing::info!(?mode, "pipelines: graphics_no_depth startup preload mode");
        mode
    })
}

/// Minimum free physical RAM and Windows commit headroom required to keep
/// unseen `graphics_no_depth` PSOs resident (4 GiB in `Auto`/`All`).
/// Drawn/bake/cull use 2 GiB. Only `Force` uses 1.5 GiB for all groups.
const PRELOAD_UNSEEN_FLOOR_BYTES: u64 = 4 << 30;
const PRELOAD_DRAWN_FLOOR_BYTES: u64 = 2 << 30;
const PRELOAD_ALL_FLOOR_BYTES: u64 = 1536 << 20;

fn preload_floor_for(mode: PreloadNoDepthMode, tier: u8) -> Option<u64> {
    match (mode, tier) {
        (PreloadNoDepthMode::Off, _) | (_, TIER_NONE) => None,
        (PreloadNoDepthMode::Drawn, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Drawn, _) => None,
        (PreloadNoDepthMode::Auto, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW) => Some(PRELOAD_UNSEEN_FLOOR_BYTES),
        (PreloadNoDepthMode::Auto, _) => None,
        (PreloadNoDepthMode::All, TIER_DRAWN) => Some(PRELOAD_DRAWN_FLOOR_BYTES),
        (PreloadNoDepthMode::All, TIER_NO_DEPTH_SHADOW | TIER_NO_DEPTH_OTHER) => {
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        }
        (PreloadNoDepthMode::Force, TIER_DRAWN | TIER_NO_DEPTH_SHADOW | TIER_NO_DEPTH_OTHER) => {
            Some(PRELOAD_ALL_FLOOR_BYTES)
        }
        _ => None,
    }
}

fn headroom_allows_preload(headroom: Option<(u64, u64)>, floor: u64) -> bool {
    match headroom {
        Some((commit, phys)) => commit >= floor && phys >= floor,
        None => true,
    }
}

// Tequila's optional broader retention, with the same physical and commit
// safeguards as normal preloading. Quad variants are substantially more
// expensive, so only the explicit "all" mode includes them.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Retention { Default, Base, All }

fn retention(raw: &str) -> Retention {
    match raw.trim().to_ascii_lowercase().as_str() {
        "base" => Retention::Base,
        "all" | "1" | "on" => Retention::All,
        _ => Retention::Default,
    }
}

// Tequila v0.2.0's recovery band applies only to opt-in extra PSOs. Keep
// the preview's 4 GiB default and never go below the drawn-pipeline floor.
fn retention_floor(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .and_then(|mb| mb.checked_mul(1 << 20))
        .filter(|&bytes| bytes >= PRELOAD_DRAWN_FLOOR_BYTES)
        .unwrap_or(PRELOAD_UNSEEN_FLOOR_BYTES)
}

#[derive(Default)]
struct RetentionChecks {
    paused: bool,
    remaining: u8,
}

impl RetentionChecks {
    fn allows(&mut self, floor: u64, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if self.remaining != 0 {
            self.remaining -= 1;
            return !self.paused;
        }
        let resume = floor.saturating_add(512 << 20);
        let needed = if self.paused { resume } else { floor };
        let free = sample().map(|(commit, physical)| commit.min(physical));
        let paused = free.is_none_or(|bytes| bytes < needed);
        if self.paused != paused {
            tracing::info!(
                paused, floor_mb = floor >> 20, free_mb = ?free.map(|n| n >> 20),
                "pipelines: extra graphics retention changed"
            );
            self.paused = paused;
        }
        // When close to the floor, check every admission. A paused group
        // only polls for recovery and cannot admit on a missed sample.
        self.remaining = if paused {
            63
        } else if free.is_some_and(|n| n >= resume) {
            31
        } else {
            0
        };
        !paused
    }
}

fn extra_retention(variant: bool) -> bool {
    static MODE: OnceLock<Retention> = OnceLock::new();
    let mode = *MODE.get_or_init(|| retention(&std::env::var("LARP_KEEP_GRAPHICS_PIPELINES").unwrap_or_default()));
    if mode == Retention::Default || (variant && mode != Retention::All) {
        return false;
    }
    static FLOOR: OnceLock<u64> = OnceLock::new();
    let floor = *FLOOR.get_or_init(|| retention_floor(std::env::var("LARP_KEEP_MIN_FREE_MB").ok().as_deref()));
    // Serialize the sample with the admission count so a slow worker cannot
    // overwrite a newer low-memory decision. PSO creation stays outside.
    static CHECKS: Mutex<RetentionChecks> = Mutex::new(RetentionChecks { paused: false, remaining: 0 });
    CHECKS.lock().unwrap_or_else(|e| e.into_inner()).allows(floor, avail_memory_headroom)
}

// Drawn and unseen pipelines can have different memory floors. Give
// each group its own sampling interval so neither can use the other's
// check. Count admissions across intervals so a delayed sample cannot
// authorize a later interval.
struct PreloadChecks {
    drawn: AtomicU64,
    unseen: AtomicU64,
}

impl PreloadChecks {
    const fn new() -> Self {
        Self { drawn: AtomicU64::new(0), unseen: AtomicU64::new(0) }
    }

    fn allows(&self, tier: u8, floor: u64, sample: impl Fn() -> Option<(u64, u64)>) -> bool {
        const SAMPLE_STRIDE: u64 = 32;
        const PAUSE_STRIDE: u64 = 64;
        const PAUSED_BIT: u64 = 1 << 63;
        const RESUME_BAND: u64 = 512 << 20;
        let group = if tier == TIER_DRAWN { &self.drawn } else { &self.unseen };
        let mut state = group.load(Ordering::Relaxed);
        loop {
            if state & PAUSED_BIT != 0 {
                let skipped = state & !PAUSED_BIT;
                if skipped != 0 && skipped.is_multiple_of(PAUSE_STRIDE) {
                    let resume_floor = floor.saturating_add(RESUME_BAND);
                    let headroom = sample();
                    if headroom_allows_preload(headroom, resume_floor) {
                        match group.compare_exchange(state, 1, Ordering::Relaxed, Ordering::Relaxed) {
                            Ok(_) => {
                                let (commit_mb, phys_mb) = headroom.map_or((0, 0), |(c, p)| (c >> 20, p >> 20));
                                tracing::info!(
                                    tier,
                                    resume_floor_mb = resume_floor >> 20,
                                    avail_commit_mb = commit_mb,
                                    avail_phys_mb = phys_mb,
                                    "pipelines: memory headroom recovered, resuming startup preload group"
                                );
                                return true;
                            }
                            Err(current) => {
                                state = current;
                                continue;
                            }
                        }
                    }
                }
                // Advance the paused skip counter without clearing PAUSED_BIT.
                let next = PAUSED_BIT | skipped.saturating_add(1);
                match group.compare_exchange(state, next, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return false,
                    Err(current) => {
                        state = current;
                        continue;
                    }
                }
            }
            if state.is_multiple_of(SAMPLE_STRIDE) {
                let headroom = sample();
                if !headroom_allows_preload(headroom, floor) {
                    let prev = group.swap(PAUSED_BIT | 1, Ordering::Relaxed);
                    if prev & PAUSED_BIT == 0 {
                        let (commit_mb, phys_mb) = headroom.map_or((0, 0), |(c, p)| (c >> 20, p >> 20));
                        tracing::info!(
                            tier,
                            floor_mb = floor >> 20,
                            avail_commit_mb = commit_mb,
                            avail_phys_mb = phys_mb,
                            "pipelines: memory floor reached for this preload group, pausing until headroom recovers"
                        );
                    }
                    return false;
                }
            }
            // Workers can sample concurrently, but only one starts the
            // interval. A late sample cannot reopen a paused group.
            match group.compare_exchange(state, state + 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(current) => state = current,
            }
        }
    }
}

static PRELOAD_RAM_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn preload_allowed_for(tier: u8) -> bool {
    static CHECKS: PreloadChecks = PreloadChecks::new();
    let Some(floor) = preload_floor_for(preload_no_depth_mode(), tier) else {
        return false;
    };
    let allowed = CHECKS.allows(tier, floor, avail_memory_headroom);
    if !allowed {
        PRELOAD_RAM_SKIPPED.fetch_add(1, Ordering::Relaxed);
    }
    allowed
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Arc<GraphicsState>>,
    queue_state: AtomicU8,
    /// Startup preload tier ([`TIER_NONE`]..=[`TIER_NO_DEPTH_OTHER`]).
    preload_tier: AtomicU8,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state).
    key: String,
    /// The frame a draw or dispatch first asked for it in ([`first_ask`]).
    asked: AtomicU64,
    /// It was made with nothing asking for it and released
    /// ([`Pending::make`]): the title's creation of it queues it no more
    /// ([`queue`]), the first draw or dispatch with it does.
    warmed: AtomicBool,
    /// Draws and dispatches dropped while it was being made: how many, the
    /// first and the last frame ([`note_dropped`]).
    #[cfg(feature = "diagnostics")]
    dropped: Mutex<Option<(u64, u64, u64)>>,
    /// The quad mask variant of this one's pipeline ([`Pending::quad_of`]),
    /// made with its graphics state.
    base: Option<Arc<Pending>>,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Arc<GraphicsState>>) -> Pending {
        let key = key_of(shaders.iter().map(|s| (s.stage, s.hash.as_str())), graphics.as_deref());
        let is_compute = matches!(shaders.as_slice(), [only] if only.stage == "compute");
        let tier = if is_compute {
            TIER_NONE
        } else if shaders
            .iter()
            .any(|s| s.cull || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
        {
            TIER_DRAWN
        } else if graphics
            .as_deref()
            .is_some_and(GraphicsState::is_depth_tested_geometry)
        {
            TIER_NONE
        } else if graphics
            .as_deref()
            .is_some_and(|g| g.targets.NumRenderTargets == 0)
        {
            TIER_NO_DEPTH_SHADOW
        } else {
            TIER_NO_DEPTH_OTHER
        };
        Pending {
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            preload_tier: AtomicU8::new(tier),
            made: OnceLock::new(),
            key,
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            base: None,
        }
    }

    /// What the quad mask variant of `base`'s host pipeline is made from
    /// (`super::quad_pipeline`): the same shaders and graphics state, and a key
    /// of its own.
    pub(crate) fn quad_of(base: &Arc<Pending>) -> Pending {
        Pending {
            shaders: base.shaders.clone(),
            graphics: None,
            queue_state: AtomicU8::new(NOT_QUEUED),
            preload_tier: AtomicU8::new(TIER_NONE),
            made: OnceLock::new(),
            key: quad_key(&base.key),
            asked: AtomicU64::new(u64::MAX),
            warmed: AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            dropped: Mutex::new(None),
            base: Some(base.clone()),
        }
    }

    fn preload_tier(&self) -> u8 {
        self.preload_tier.load(Ordering::Relaxed)
    }

    fn mark_preload_drawn(&self) {
        if !self.computes() {
            self.preload_tier.store(TIER_DRAWN, Ordering::Relaxed);
        }
    }

    fn should_preload_keep(&self) -> bool {
        if self.computes() {
            return false;
        }
        let tier = self.preload_tier();
        (tier != TIER_NONE && preload_allowed_for(tier))
            || (self.asked.load(Ordering::Relaxed) == u64::MAX && extra_retention(self.base.is_some()))
    }

    /// What identifies it across runs ([`key_of`]).
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline, and keeps it if it is a compute pipeline,
    /// if a draw has asked for it or if it cannot be made (which is kept
    /// as the answer); a graphics pipeline nothing has asked for is
    /// released, its blob on disk, and stands as not queued again. That
    /// choice is made under the queue's lock, where a first ask queues it
    /// ([`start`]): an ask before the choice is seen by it, and one after
    /// finds the pipeline not queued.
    fn make(&self, prebind_on_worker: bool) {
        if self.made.get().is_some() {
            return;
        }
        let host = || match &self.base {
            _ if self.shaders.iter().any(|shader| left_out_on_amd(&shader.hash)) => {
                tracing::info!(pipeline = %self.key, "skipping AMD glass prepass (LARP_AMD_GLASS_PREPASS=1 forces compilation)");
                None
            }
            None => HostPipeline::new(&self.shaders, self.graphics.as_deref(), false),
            Some(base) => {
                let made = HostPipeline::new(&self.shaders, base.graphics.as_deref(), true);
                if let Some(p) = &made {
                    tracing::debug!(shaders = ?self.shaders, pixel_stage_added = p.quad_stage, "quad mask variant: made");
                    #[cfg(feature = "diagnostics")]
                    crate::draw::quad_variant_made(p.quad_stage);
                }
                made
            }
        };
        // A graphics pipeline nothing has asked for is made only for its
        // blob (released below), so not at all when its blob is there
        // already (`super::blobs::unless_on_disk` or `super::manifest`): at a
        // start after the first, the listed ones with a blob on disk are passed
        // over undescribed (no shader translation, no root signature).
        // Non-async (`graphics_no_depth`, bake, cull) and previously drawn
        // pipelines bypass warming (`keep_preload`) so their host PSOs are
        // loaded from disk blobs into RAM at startup, eliminating multi-second
        // mid-gameplay draw-thread stalls.
        let keep_preload = self.should_preload_keep();
        let is_compute = self.computes();
        let warming = !is_compute && !keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX;
        let expected = if warming { super::manifest::expected(&self.key) } else { None };
        let decision = super::manifest::warm_decision(
            super::manifest::mode(),
            warming,
            expected.is_some(),
            expected.as_deref().is_some_and(super::blobs::on_disk),
        );
        let skip = decision == super::manifest::Warm::Skip;
        let warmed = warm_or_make(
            skip,
            || {
                forget_described();
                let (made, passed) = super::blobs::unless_on_disk(warming, host);
                let name = super::blobs::take_last_name();
                let checked = match (decision, expected.as_deref()) {
                    (super::manifest::Warm::Verify, Some(expected)) => {
                        super::manifest::verified(&self.key, expected, name.as_deref())
                    }
                    _ => true,
                };
                // Only graphics and mesh pipelines can ever use a manifest entry.
                if !is_compute && (made.is_some() || passed) {
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                } else if !checked {
                    super::manifest::forget(&self.key);
                }
                (made, passed)
            },
            || self.release_if_unasked(),
            || {
                forget_described();
                let made = host();
                if made.is_some() {
                    let name = super::blobs::take_last_name();
                    super::manifest::note(&self.key, name, super::samplers::take_run_own());
                }
                made
            },
        );
        let (passed_over, skipped) = passed_over_counted(skip, warmed.is_none());
        if passed_over {
            super::blobs::PASSED_OVER.fetch_add(1, Ordering::Relaxed);
        }
        if skipped {
            super::manifest::SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
        let Some(mut made) = warmed else {
            notify_done();
            return;
        };
        let compute = made.is_some() && is_compute;
        let keep = made.is_none() || compute || keep_preload || {
            let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
            if !asked {
                self.warmed.store(true, Ordering::Relaxed);
                self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
            }
            asked
        };
        if keep {
            // No queue lock here. Only startup workers may exercise a retained
            // PSO while it is private, before publishing it to draw/dispatch.
            if prebind_on_worker && (compute || keep_preload) && let Some(p) = made.as_mut() {
                prebind::record(self, p);
            }
            let kept = if compute {
                &KEPT_COMPUTE
            } else if keep_preload && self.asked.load(Ordering::Relaxed) == u64::MAX {
                &KEPT_PRELOADED
            } else {
                &KEPT_FOR_DRAWS
            };
            kept.fetch_add(u64::from(made.is_some()), Ordering::Relaxed);
            let _ = self.made.set(made);
            // Full fence before reading `DONE_WAITERS` in `notify_done` so a waiter
            // that increments `DONE_WAITERS` before re-checking `self.made.get()`
            // can never miss a wakeup.
            std::sync::atomic::fence(Ordering::SeqCst);
        } else {
            RELEASED.fetch_add(1, Ordering::Relaxed);
            drop(made);
        }
        notify_done();
        #[cfg(feature = "diagnostics")]
        if let Some((count, first, last)) = self.dropped.lock().unwrap_or_else(|e| e.into_inner()).take() {
            tracing::debug!(
                count,
                first,
                last,
                shaders = %self.named(),
                "pipeline: made after draws or dispatches with it were dropped while it was being made"
            );
        }
    }

    // A translator panic must finish the request just like a driver refusal.
    // The worker and synchronous paths can then retire their normal counters.
    fn make_caught(&self) {
        self.make_with(|p| p.make(false));
    }

    fn make_with(&self, make: impl FnOnce(&Self)) {
        // OnceLock leaves an interrupted translation uninitialized. Publish
        // a terminal result for this PSO only. Preserve any existing answer.
        if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(self))) {
            let _ = self.made.set(None);
            std::sync::atomic::fence(Ordering::SeqCst);
            notify_done();

            // Clear any interrupted warm-only pass, blob name and sampler notes
            // before this same thread takes the next job.
            let _ = super::blobs::unless_on_disk(false, || ());
            forget_described();
            let message = panic.downcast_ref::<String>().map(String::as_str)
                .or_else(|| panic.downcast_ref::<&'static str>().copied())
                .unwrap_or("non-string panic");
            tracing::error!(
                key = %self.key,
                shaders = ?self.shaders,
                panic = message,
                "host pipeline: compilation panicked, marking this pipeline failed"
            );
        }
    }

    /// Whether it is a compute pipeline.
    fn computes(&self) -> bool {
        matches!(self.shaders.as_slice(), [only] if only.stage == "compute")
    }

    /// Releases a passed-over warming pipeline if no draw asked for it
    /// meanwhile; returns `true` when released.
    fn release_if_unasked(&self) -> bool {
        let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let asked = self.asked.load(Ordering::Relaxed) != u64::MAX;
        if !asked {
            self.warmed.store(true, Ordering::Relaxed);
            self.queue_state.store(NOT_QUEUED, Ordering::Relaxed);
        }
        !asked
    }

    /// What the host driver compiles for it, one key per shader ([`Queue::pop`]):
    /// the shared container (never freed), and the low bit for a quad mask
    /// variant's pixel stage, which is a program of its own.
    fn stage_keys(&self) -> impl Iterator<Item = (usize, &AtomicU8)> + '_ {
        let quad = self.base.is_some();
        self.shaders.iter().map(move |s| {
            let key = Arc::as_ptr(s) as usize | usize::from(quad && s.stage == "pixel");
            (key, &s.compile_started)
        })
    }

    /// Whether what a draw or dispatch with it would have written can be
    /// lost for good when it is dropped ([`wait_lasting`]): a dispatch's
    /// results are read by later passes and frames, and the title's
    /// decoration bake draws its characters' skin once, while it loads.
    fn lasting(&self) -> bool {
        self.computes()
            || self.shaders.iter().any(|s| crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str()))
    }

    /// Graphics state of this pipeline, following `base` for quad-mask
    /// variants whose state lives on the base pipeline.
    fn graphics_state(&self) -> Option<&GraphicsState> {
        self.graphics
            .as_deref()
            .or_else(|| self.base.as_deref().and_then(|b| b.graphics.as_deref()))
    }

    /// Whether this pipeline is a non-lasting depth-tested world geometry,
    /// depth-only/shadow, or quad-mask geometry pipeline that can compile
    /// asynchronously without stalling the frame.
    fn is_async_geometry(&self) -> bool {
        !self.lasting()
            && self
                .graphics_state()
                .is_some_and(GraphicsState::is_depth_tested_geometry)
    }

    /// Its shaders with the title's names for them, from their containers
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn named(&self) -> String {
        let named: Vec<String> = self
            .shaders
            .iter()
            .map(|s| format!("{} {} {}", s.stage, s.hash, entry_name(&s.container).unwrap_or("?")))
            .collect();
        named.join(", ")
    }
}

/// What identifies a title pipeline across runs: its shaders, by stage and
/// container hash, and all its graphics state holds.
pub(crate) fn key_of<'a>(shaders: impl Iterator<Item = (&'a str, &'a str)>, graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for (stage, hash) in shaders {
        key.update(stage.as_bytes());
        key.update(hash.as_bytes());
    }
    key.update(graphics.map(GraphicsState::describe).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// The host pipeline [`Pending::make`] ends with for a pipeline, or `None`
/// if it was passed over for its blob and released ([`Pending::release_if_unasked`]).
fn warm_or_make<P>(
    skip: bool,
    describe: impl FnOnce() -> (Option<P>, bool),
    release: impl FnOnce() -> bool,
    make: impl FnOnce() -> Option<P>,
) -> Option<Option<P>> {
    let (made, passed) = if skip { (None, true) } else { describe() };
    if passed {
        if release() {
            return None;
        }
        return Some(make());
    }
    Some(made)
}

/// Which counters a pipeline [`warm_or_make`] passed over adds to:
/// `super::blobs::PASSED_OVER`, and `super::manifest::SKIPPED` when the warm
/// manifest passed it over (`skip`). Neither unless it was `released`.
fn passed_over_counted(skip: bool, released: bool) -> (bool, bool) {
    (released, released && skip)
}

/// Forgets what this thread's last description left for the warm manifest
/// before [`Pending::make`] describes a pipeline.
fn forget_described() {
    let _ = super::blobs::take_last_name();
    let _ = super::samplers::take_run_own();
}

/// The title's name of a shader (`PS_<name>_<hash>_Wrapped`), as its
/// container holds it (diagnostics).
#[cfg(feature = "diagnostics")]
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// A draw or dispatch with `p` was dropped while it was being made
/// (diagnostics): its first such drop is said at once, with the shaders'
/// names; how many there were, and in which frames, when it is made. (The
/// frame lines' counts of drops by reason cover one second in five.)
#[cfg(feature = "diagnostics")]
pub(crate) fn note_dropped(p: &Pending) {
    let frame = crate::frame::current();
    let mut dropped = p.dropped.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((count, _, last)) = dropped.as_mut() {
        *count += 1;
        *last = frame;
        return;
    }
    *dropped = Some((1, frame, frame));
    drop(dropped);
    tracing::debug!(
        frame,
        lasting = p.lasting(),
        shaders = %p.named(),
        "pipeline: a draw or dispatch dropped while it is being made (the first with this pipeline)"
    );
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Graphics pipelines kept for the draws that asked for them, graphics
/// pipelines preloaded into RAM at startup (`graphics_no_depth` + previously
/// drawn), compute pipelines (all kept), and the graphics pipelines released
/// as soon as made because nothing had asked ([`Pending::make`]).
static KEPT_FOR_DRAWS: AtomicU64 = AtomicU64::new(0);
static KEPT_PRELOADED: AtomicU64 = AtomicU64::new(0);
static KEPT_COMPUTE: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
/// Active waiters sleeping on [`DONE`], updated with `SeqCst` so
/// [`notify_done`] skips locking [`DONE`] when 0 without losing a wakeup (`#4037`).
static DONE_WAITERS: AtomicUsize = AtomicUsize::new(0);

struct DoneWaiter;
impl DoneWaiter {
    fn enter() -> Self {
        DONE_WAITERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}
impl Drop for DoneWaiter {
    fn drop(&mut self) {
        DONE_WAITERS.fetch_sub(1, Ordering::SeqCst);
    }
}

fn notify_done() {
    if DONE_WAITERS.load(Ordering::SeqCst) != 0 {
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Waiting allowed per title frame, over all threads.
const WAIT_BUDGET: Duration = Duration::from_millis(500);

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Non-blocking peek: returns the host pipeline only if already compiled,
/// without queuing, waiting, or advancing drop/quad tracking.
pub(crate) fn peek(p: &Arc<Pending>) -> Option<&HostPipeline> {
    p.made.get().and_then(Option::as_ref)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if let Some(made) = p.made.get() {
        if p.asked.load(Ordering::Relaxed) == u64::MAX {
            let frame = crate::frame::current();
            if p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
                if !p.computes() {
                    super::created::note_drawn(&p.key);
                }
                if let Some(base) = &p.base {
                    // The next start makes the variant with its pipeline ([`listed`]).
                    super::created::note_quad(&base.key);
                }
            }
        }
        return made.as_ref();
    }
    let frame = crate::frame::current();
    if p.asked.load(Ordering::Relaxed) == u64::MAX
        && p.asked.compare_exchange(u64::MAX, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        if !p.computes() {
            super::created::note_drawn(&p.key);
        }
        if let Some(base) = &p.base {
            // The next start makes the variant with its pipeline ([`listed`]).
            super::created::note_quad(&base.key);
        }
    }
    start(p, REQUESTED);
    if p.shaders.iter().any(|shader| shader.cull) {
        wait_for(p, frame);
    } else if waits_for_all() {
        // Non-lasting quad mask variants seamlessly fall back to their base
        // pipeline (`draw::State::quad_pipeline`) while workers finish building
        // them (#1640), eliminating multi-second title-thread stalls.
        let skip_quad = p.base.is_some() && !p.lasting() && !quad_variant_waits();
        if !skip_quad && (!p.is_async_geometry() || wait_all_graphics()) {
            wait_for(p, frame);
        }
    } else {
        wait(p, frame);
        if p.made.get().is_none() && p.lasting() && p.asked.load(Ordering::Relaxed) == frame {
            wait_lasting(p, frame);
        }
    }
    p.made.get()?.as_ref()
}

/// `LARP_WAIT_PIPELINES=1` forces synchronous waits even on depth-tested world
/// geometry and shadow PSOs (useful for deterministic benchmarks or debugging).
fn wait_all_graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_WAIT_PIPELINES").is_some_and(|v| v == "1"))
}

/// `LARP_QUAD_VARIANT_WAIT=1` restores synchronous waiting on non-lasting quad
/// mask PSO variants (#1640). Off by default so draws fall back to the base PSO
/// while background workers compile unseen variants.
fn quad_variant_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_QUAD_VARIANT_WAIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("pipelines: draws wait for their quad mask variant being made (LARP_QUAD_VARIANT_WAIT)");
        }
        on
    })
}

/// Whether a draw or dispatch whose pipeline is being made waits for it,
/// however long that takes: nothing is dropped for a pipeline that is
/// being made. On where the title's watchdog can be fed
/// ([`feed_watchdog_at`]: this build of the title); otherwise the frame's
/// budget ([`wait`]) and the waits past it ([`wait_lasting`]).
///
/// Two cold runs dropped the first frames of work the title
/// sets up once and then carries from frame to frame (hair strands, the
/// sky's and the lights' caches), and stayed wrong minutes after every
/// pipeline was made (hair broken, the scene darker); a warm run,
/// same build, dropped almost nothing and was right. A warm run's late
/// pipeline is rare (18 first drops in all of it) and costs one load or
/// compile (a tenth of a second mostly; graphics ones are made on the
/// waiting thread), so it is waited for too.
fn waits_for_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = HEARTBEAT.load(Ordering::Relaxed) != 0;
        tracing::info!(
            on,
            "pipelines: draws and dispatches wait for every pipeline being made, however long (where the title's \
             watchdog is fed)"
        );
        on
    })
}

/// The title's watchdog heartbeat (0: not known for this build).
static HEARTBEAT: AtomicUsize = AtomicUsize::new(0);

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`).
pub(crate) fn feed_watchdog_at(at: usize) {
    HEARTBEAT.store(at, Ordering::Relaxed);
    feeder();
}

/// Whether the watchdog is fed for the whole run and not only while a title
/// thread waits for a pipeline: with GPU-based validation on
/// (`LARP_D3D12_GBV` with the debug layer; `crate::host`). Validation
/// patches every shader, a pipeline's first use then takes a third of a
/// second to a second with no title thread in [`wait_for`], and the
/// world's first frame outlasts the watchdog's 30 seconds (one run
/// was ended by the watchdog). A frame's time under validation
/// says nothing the watchdog should judge.
fn feeds_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DEBUG").is_some()
            && std::env::var_os("LARP_D3D12_GBV").is_some()
    })
}

/// Title threads waiting in [`wait_for`] now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);

/// A stretch of time in which title threads waited for pipelines
/// ([`wait_for`]), from the first wait to the last one's end with less
/// than a second between waits.
struct Episode {
    began: Instant,
    frame: u64,
    /// Library loads and compiles so far when it began, and those made by
    /// title threads ([`MADE_HERE`]).
    made: u64,
    here: u64,
    waits: u64,
    longest: Duration,
    /// When the last wait ended (`None` while one is under way).
    ended: Option<Instant>,
    /// When it was last said while under way ([`tell_episode`]).
    told: Option<Instant>,
}

static EPISODE: Mutex<Option<Episode>> = Mutex::new(None);

/// Library loads and compiles so far.
fn made_so_far() -> u64 {
    super::blobs::MADE.load(Ordering::Relaxed) + super::blobs::LOADED.load(Ordering::Relaxed)
}

/// Episodes under a second, and their milliseconds (said in the
/// "host pipelines: all made" line).
static SHORT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` until it is made: on this thread if no worker has taken
/// it, else until the worker is done. The watchdog is fed meanwhile
/// ([`feeder`]).
///
/// A compute pipeline is made here too, not put at the front of the queue
/// for a worker: in one cold run a thread that waited hid the title's next
/// dispatch, so one pipeline was made at a time (240 compute
/// pipelines, one or two in flight, 7 of the 8 workers idle). With every
/// pipeline queued at creation ([`created`]) the workers are all busy, and
/// a pipeline put at the front waited for one of them to come free; made
/// here, the title's next need is a compiler of its own beside the
/// workers. (The budgeted waits leave compute to the workers: a compile
/// can take many seconds, and those waits can end.)
fn wait_for(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait until made");
    feeder();
    if IN_WAIT.fetch_add(1, Ordering::Relaxed) == 0 {
        let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
        match episode.as_mut() {
            Some(e) => e.ended = None,
            None => {
                *episode = Some(Episode {
                    began: Instant::now(),
                    frame,
                    made: made_so_far(),
                    here: MADE_HERE.load(Ordering::Relaxed),
                    waits: 0,
                    longest: Duration::ZERO,
                    ended: None,
                    told: None,
                })
            }
        }
    }
    let started = Instant::now();
    let made_here_flag = claim(p);
    if made_here_flag {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineMake, frame);
        make_here(p);
    } else if p.made.get().is_none() {
        let _noted = crate::stall::doing(crate::stall::Doing::PipelineWait, frame);
        let _waiter = DoneWaiter::enter();
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut said = Duration::from_secs(60);
        while p.made.get().is_none() {
            held = done.wait_timeout(held, Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
            if started.elapsed() >= said {
                said *= 2;
                tracing::warn!(
                    s = started.elapsed().as_secs(),
                    being_made = waiting(),
                    shaders = ?p.shaders,
                    "pipeline: a draw or dispatch is still waiting for it"
                );
            }
        }
    }
    let waited = started.elapsed();
    crate::host::note_hitch_us(crate::host::HITCH_PSO_WAIT, waited.as_micros() as u64);
    if waited >= Duration::from_millis(50) {
        let kind = if p.computes() {
            "compute"
        } else if p.lasting() {
            "bake"
        } else if p
            .graphics_state()
            .is_some_and(GraphicsState::is_depth_tested_geometry)
        {
            "graphics_depth"
        } else {
            "graphics_no_depth"
        };
        let rts = p
            .graphics_state()
            .map_or(0, |g| g.targets.NumRenderTargets);
        tracing::info!(
            ms = waited.as_millis() as u64,
            kind,
            rts,
            made_here = made_here_flag,
            frame,
            being_made = waiting(),
            shaders = ?p.shaders,
            "pipeline: stall on draw/dispatch"
        );
    }
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(e) = episode.as_mut() {
        e.waits += 1;
        e.longest = e.longest.max(waited);
        if IN_WAIT.fetch_sub(1, Ordering::Relaxed) == 1 {
            e.ended = Some(Instant::now());
        }
    } else {
        IN_WAIT.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Ends the episode if no wait is under way and the last ended a second
/// ago or more: said in a line if it took a second or more.
fn end_episode() {
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_ref() else { return };
    let Some(ended) = e.ended else { return };
    if IN_WAIT.load(Ordering::Relaxed) != 0 || ended.elapsed() < Duration::from_secs(1) {
        return;
    }
    let took = ended.duration_since(e.began);
    if took >= Duration::from_secs(1) {
        tracing::debug!(
            frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
            first_frame = e.frame,
            s = format_args!("{:.1}", took.as_secs_f64()),
            pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
            waits = e.waits,
            longest_s = format_args!("{:.1}", e.longest.as_secs_f64()),
            still_being_made = waiting(),
            "pipelines: title threads waited for pipelines being made"
        );
    } else {
        SHORT[0].fetch_add(1, Ordering::Relaxed);
        SHORT[1].fetch_add(took.as_millis() as u64, Ordering::Relaxed);
    }
    *episode = None;
}

/// Says an episode under way every 30 s (its end is said by
/// [`end_episode`]; in one run it never ended, and no single wait reached
/// the minute that [`wait_for`] warns at): how long so far, the pipelines
/// made meanwhile (by anyone: loaded or compiled), and who is making what.
fn tell_episode() {
    const EVERY: Duration = Duration::from_secs(30);
    let mut episode = EPISODE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(e) = episode.as_mut() else { return };
    if e.told.unwrap_or(e.began).elapsed() < EVERY {
        return;
    }
    e.told = Some(Instant::now());
    let workers = WORKERS.load(Ordering::Relaxed);
    let busy = BUSY.load(Ordering::Relaxed);
    tracing::debug!(
        s = e.began.elapsed().as_secs(),
        first_frame = e.frame,
        frames_begun_meanwhile = crate::frame::current().saturating_sub(e.frame),
        pipelines_made_meanwhile = made_so_far().saturating_sub(e.made),
        made_by_title_threads = MADE_HERE.load(Ordering::Relaxed).saturating_sub(e.here),
        waits_ended = e.waits,
        title_threads_waiting = IN_WAIT.load(Ordering::Relaxed),
        title_threads_making = HERE_NOW.load(Ordering::Relaxed),
        workers_making = busy,
        workers_idle = workers.saturating_sub(busy),
        being_made = waiting(),
        "pipelines: title threads are waiting for pipelines being made (every 30 s while it lasts)"
    );
}

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while pipelines are queued or being made ([`WAITING`]) or a title thread
/// waits for one, or all the time ([`feeds_always`]) (its heartbeat changes,
/// as when the title advances: the watchdog ends the title after 30 seconds
/// without a change), and ends the wait episodes ([`end_episode`]).
///
/// While the queue is not empty, and not only while a title thread waits
/// in here: at its start the title maps its memory pool for some hundred
/// frames' worth of time without ending a frame, in no call of ours, and
/// that stretch grows with what the workers compile beside it (2.3 s with
/// every pipeline loaded from its blob in one run; with the blobs refused
/// and compiled anew, 88 s in another, and three more were ended by
/// the watchdog 30 s into it with no wait of ours under way).
fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("larp-watchdog-feed".into()).spawn(|| {
            let mut fed = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let at = HEARTBEAT.load(Ordering::Relaxed);
                if at != 0
                    && (WAITING.load(Ordering::Relaxed) != 0
                        || IN_WAIT.load(Ordering::Relaxed) != 0
                        || AT_PHASES.load(Ordering::Relaxed)
                        || feeds_always())
                {
                    // SAFETY: the heartbeat of this build of the title
                    // (`larp_loader::watchdog_heartbeat`), an aligned
                    // 8-byte value in its mapped data; the title only
                    // stores times there and compares them.
                    unsafe { (*(at as *const AtomicU64)).fetch_add(1, Ordering::Relaxed) };
                    FEEDS.fetch_add(1, Ordering::Relaxed);
                    if !fed {
                        fed = true;
                        if feeds_always() {
                            tracing::info!("title's watchdog: fed for the whole run (GPU-based validation is on)");
                        } else {
                            tracing::info!("title's watchdog: fed while pipelines are being made");
                        }
                    }
                }
                end_episode();
                tell_episode();
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

/// Times the watchdog was fed ([`feeder`]).
static FEEDS: AtomicU64 = AtomicU64::new(0);

/// The waits past the frame's budget ([`wait_lasting`]) go only to work
/// the title asks for once (as first made they did not):
///
/// - Only in the frame a pipeline is first asked for. A program the title
///   runs every frame asks again in the next one and loses one frame's
///   output; one it runs once has no next frame. At world entry in one cold run
///   753 pipelines' lasting work and 562 others
///   were dropped in one frame; "made after drops" showed most of them
///   running every frame (CS_ComputeImposterTransform: 16,294 dispatches
///   dropped over 54 frames), and 15 of the 17 waits were lost, at
///   4 s a frame, until the 60 s the run had were gone.
/// - The pipeline waited for goes to the front of the queue: it waited
///   behind the 1,145 asked for before it, which a 4 s wait cannot outlast.
/// - In place of 60 s per run: waits bank a quarter of the time that
///   passes, up to this, so later once-work (a character baked as it
///   streams in) still finds some, and frames are held for no more than a
///   quarter of any long stretch.
const LASTING_BANK: Duration = Duration::from_secs(8);

/// Puts `p`, asked for and not taken by a worker yet, at the front of the queue.
fn bump(p: &Arc<Pending>) {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) == REQUESTED {
        // The entry further back is passed over once a worker has taken it.
        queue.requested.push_front(p.clone());
    }
}

/// A draw or dispatch keeps what it would write when its pipeline is still
/// being made:
///
/// - A graphics pipeline no worker has taken yet is made by the title's
///   thread that waits for it, within the frame's wait ([`wait`]), not
///   behind the queued ones. In one run the workers were
///   at the compute programs a change had made new (1,757 queued), and the
///   decoration bake's first draw (`PS_BakeDecorations`) waited
///   its 500 ms for one of them to come free and was dropped: its pipeline
///   was made 0.8 s after its first bind, the driver's part in 11 ms.
///   Graphics pipelines took a driver at most 2.1 s in those runs
///   (90% under 0.45 s); compute pipelines up to 14 s (90% under 2.6 s),
///   and are left to the workers.
/// - A draw or dispatch whose loss lasts ([`Pending::lasting`]) waits on
///   past the frame's wait ([`wait_lasting`]).
///
/// Takes `p` from the queue for the calling thread to make, if it is queued
/// and no worker has taken it ([`Queue::pop`] passes it over then); whether
/// it did.
fn claim(p: &Pending) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let state = p.queue_state.load(Ordering::Relaxed);
    if state != QUEUED && state != REQUESTED {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Makes `p` on this thread ([`claim`]ed): counted as a worker counts it,
/// and the last one made says the queue ran out as a worker would (in one run
/// title threads made the last ones of world entry, and the "all
/// made" line after it never came).
fn make_here(p: &Pending) {
    HERE_NOW.fetch_add(1, Ordering::Relaxed);
    p.make_caught();
    HERE_NOW.fetch_sub(1, Ordering::Relaxed);
    MADE_HERE.fetch_add(1, Ordering::Relaxed);
    finished();
}

/// Pipelines made by the title's threads that waited for them ([`claim`]).
static MADE_HERE: AtomicU64 = AtomicU64::new(0);
/// Title threads making a pipeline now ([`make_here`]), workers making one
/// now, and workers started ([`workers`]).
static HERE_NOW: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicU64 = AtomicU64::new(0);
static WORKERS: AtomicU64 = AtomicU64::new(0);

/// Pipelines being made now, by workers and by title threads.
pub(crate) fn making_now() -> u64 {
    BUSY.load(Ordering::Relaxed) + HERE_NOW.load(Ordering::Relaxed)
}

/// What all of a frame's waits past its budget may take ([`wait_lasting`]).
const LASTING_FRAME: Duration = Duration::from_secs(4);

/// Waits on for `p` after the frame's budget ([`wait`]) when what its draw
/// or dispatch writes would be lost for good: up to [`LASTING_FRAME`] for
/// all of a frame's such waits together, and what is banked
/// ([`LASTING_BANK`]), so no frame is held anywhere near the title's watchdog (about 30 s
/// without its main thread advancing, `larp-loader` `hooks`). A compute
/// pipeline is waited for, not made here: one can take a driver many
/// seconds, and a wait can end.
fn wait_lasting(p: &Arc<Pending>, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait past the frame's budget");
    /// The frame `frame_spent` is of; what was taken of it; what is
    /// banked ([`LASTING_BANK`]) and when that was last counted.
    struct Spent {
        frame: u64,
        frame_spent: Duration,
        bank: Option<(Duration, Instant)>,
    }
    static SPENT: Mutex<Spent> = Mutex::new(Spent {
        frame: u64::MAX,
        frame_spent: Duration::ZERO,
        bank: None,
    });
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame != frame {
            (spent.frame, spent.frame_spent) = (frame, Duration::ZERO);
        }
        let now = Instant::now();
        let (banked, at) = spent.bank.unwrap_or((LASTING_BANK, now));
        let room = (banked + now.duration_since(at) / 4).min(LASTING_BANK);
        spent.bank = Some((room, now));
        let left = LASTING_FRAME.saturating_sub(spent.frame_spent).min(room);
        spent.frame_spent += left;
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = banked.saturating_sub(left);
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        bump(p);
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.frame == frame {
            spent.frame_spent = spent.frame_spent.saturating_sub(left - waited);
        }
        if let Some((banked, _)) = spent.bank.as_mut() {
            *banked = (*banked + (left - waited)).min(LASTING_BANK);
        }
    }
    let kept = p.made.get().is_some();
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::debug!(
            frame,
            ms = waited.as_millis() as u64,
            kept,
            "pipeline: a draw or dispatch whose loss would last waited for it past the frame's budget (the first)"
        );
    });
    KEPT[usize::from(!kept)].fetch_add(1, Ordering::Relaxed);
    KEPT_MS.fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
}

/// Waits past the frames' budgets ([`wait_lasting`]) that ended with the
/// pipeline made, and those that did not; and their milliseconds.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static KEPT_MS: AtomicU64 = AtomicU64::new(0);

/// Waits until `p` is made or `left` has passed.
fn until_made(p: &Pending, left: Duration) {
    if p.made.get().is_some() {
        return;
    }
    let started = Instant::now();
    let _waiter = DoneWaiter::enter();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// The key of the quad mask variant of the pipeline with `key`.
fn quad_key(key: &str) -> String {
    blake3::hash(format!("{key} quad mask").as_bytes()).to_hex()[..32].to_owned()
}

/// Title pipelines by key: the title's creation of one the list named
/// gets the one queued or made already, and so does a second creation of
/// the same.
static SHARED: Mutex<Option<HashMap<String, Arc<Pending>>>> = Mutex::new(None);

/// The one pipeline with `p`'s key.
pub(crate) fn shared(p: Pending) -> Arc<Pending> {
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    shared.get_or_insert_with(HashMap::new).entry(p.key.clone()).or_insert_with(|| Arc::new(p)).clone()
}

/// Hands `p` to the workers unless it is queued or made, or one of its
/// shaders is skipped (`LARP_SKIP_PIPELINES`).
fn queue(p: &Arc<Pending>) {
    // One made and released already has its blob: its first draw makes it.
    if p.warmed.load(Ordering::Relaxed) {
        return;
    }
    if super::skipped_shader(&p.shaders).is_none() && !p.shaders.is_empty() {
        start(p, QUEUED);
    }
}

/// Lazy mode skips replay of the full creation list. Still prepare the
/// pipelines a cutscene cannot afford to wait on during its first shots.
fn lazy_pipelines() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_LAZY_PIPELINES")
            .is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"))
    })
}

/// Share one snapshot with the list reader. A title creation can win the
/// race with listed() and put a pipeline on the workers' queue first.
/// Mark it *before* either path can warm and discard a previously used PSO.
fn prior_draws() -> &'static HashSet<String> {
    static DRAWN: OnceLock<HashSet<String>> = OnceLock::new();
    DRAWN.get_or_init(super::created::drawn)
}

fn preload_on_creation(lazy: bool, compute: bool, tier: u8) -> bool {
    !lazy || compute || tier == TIER_DRAWN
}

/// Compute dispatches are synchronous. Deferring them to their first
/// dispatch can cost seconds of the opening sequence while its clock runs.
/// In lazy mode use the title's own two creation batches, with the usual
/// startup workers and render-phase fence, without replaying every permutation.
pub(crate) fn created(p: Pending) -> Arc<Pending> {
    static START: std::sync::Once = std::sync::Once::new();
    let lazy = lazy_pipelines();
    START.call_once(|| {
        if lazy {
            set_worker_phase(&HOLD, true);
            LISTED_QUEUED.store(true, Ordering::Relaxed);
            tracing::info!(drawn = prior_draws().len(), "pipelines: selective startup for lazy compilation");
            progress();
        } else {
            listed();
        }
    });
    CREATED[usize::from(p.computes())].fetch_add(1, Ordering::Relaxed);
    let p = shared(p);
    if !p.computes() && prior_draws().contains(p.key()) {
        p.mark_preload_drawn();
    }
    if preload_on_creation(lazy, p.computes(), p.preload_tier()) {
        queue(&p);
    }
    if lazy && !p.computes() {
        static QUADS: OnceLock<HashSet<String>> = OnceLock::new();
        if QUADS.get_or_init(super::created::quads).contains(p.key()) {
            let q = shared(Pending::quad_of(&p));
            q.mark_preload_drawn();
            queue(&q);
        }
    }
    p
}

/// Queues every pipeline the list of earlier runs names
/// (`super::created`), on a thread of its own, and starts the progress
/// ([`progress`]). The title creates its first pipelines in its first
/// seconds, before its menu; from then the workers have the whole set, the
/// second batch included, which the title itself creates only when its
/// world loads.
///
/// With each listed pipeline the quad mask variant ([`Pending::quad_of`])
/// if it draws to a target set a variant was drawn with. The title sets a
/// quad sample mask for the fading draws of its G-buffer draw lists, LOD
/// cross-fades and entity alpha, and one title pipeline serves its masked
/// and unmasked draws:
/// which pipelines fade is said only at the draw, but a creation
/// says what it draws to. In one run 382 of the 451 pipelines with a
/// variant drew to the two six-target sets, which 6,924 of the listed
/// creations do.
fn listed() {
    set_worker_phase(&HOLD, true);
    let spawned = std::thread::Builder::new().name("larp-pipelines-listed".into()).spawn(|| {
        let began = Instant::now();
        // Before any listed pipeline is queued: those it names with a blob on
        // disk are passed over undescribed (`Pending::make`).
        super::manifest::load();
        let list = super::created::list();
        let mut containers = super::created::containers();
        let with_variant = super::created::quads();
        let drawn_keys = prior_draws();
        let target_sets: HashSet<String> = if with_variant.is_empty() {
            HashSet::new()
        } else {
            list.iter()
                .filter(|listed| with_variant.contains(&listed.key()))
                .filter_map(|listed| Some(listed.graphics()?.target_set()))
                .collect()
        };
        let [mut queued, mut variants, mut without_shader, mut drawn_marked] = [0u64; 4];
        for listed in &list {
            let shaders: Option<Vec<Arc<Shader>>> = listed
                .shaders
                .iter()
                .map(|(stage, hash)| containers.get_mut(hash).map(|stored| stored.resolve(stage)))
                .collect();
            let Some(shaders) = shaders else {
                without_shader += 1;
                continue;
            };
            let graphics = listed.graphics();
            let variant = !target_sets.is_empty()
                && graphics.as_ref().is_some_and(|g| target_sets.contains(&g.target_set()));
            let p = shared(Pending::new(shaders, graphics));
            if drawn_keys.contains(p.key()) {
                p.mark_preload_drawn();
                drawn_marked += 1;
            }
            queue(&p);
            queued += 1;
            if variant {
                let q = shared(Pending::quad_of(&p));
                if drawn_keys.contains(q.key()) {
                    q.mark_preload_drawn();
                    drawn_marked += 1;
                }
                queue(&q);
                variants += 1;
            }
        }
        tracing::info!(
            listed = list.len(),
            queued,
            quad_mask_variants = variants,
            drawn_preloads = drawn_marked,
            their_target_sets = target_sets.len(),
            without_a_stored_shader = without_shader,
            ms = began.elapsed().as_millis() as u64,
            "pipelines: those of the title's creations in earlier runs are queued"
        );
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread to queue the listed ones");
        LISTED_QUEUED.store(true, Ordering::Relaxed);
    }
    progress();
}

/// Whether [`listed`] has queued all it had.
static LISTED_QUEUED: AtomicBool = AtomicBool::new(false);

/// Initial compilation stays in burst mode through the first uninterrupted
/// empty interval, including when the player has already pressed Start.
static HOLD: AtomicBool = AtomicBool::new(false);

pub(super) fn startup_active() -> bool {
    HOLD.load(Ordering::Relaxed)
}

fn end_startup() {
    set_worker_phase(&HOLD, false);
    prebind::finish();
}

const HOLD_EMPTY: Duration = Duration::from_secs(3);

/// Whether the title stands in [`wait_until_all_made`] (its watchdog is
/// fed meanwhile, [`feeder`]).
static AT_PHASES: AtomicBool = AtomicBool::new(false);

/// Returns when no pipeline is queued or being made: called on the
/// title's thread where the title itself waits for all its pipeline jobs,
/// at the end of the routine that builds its render phases
/// (`frame_render_phases_create`).
/// That routine's constructors create the
/// title's second batch, some 23,500 pipelines, after the start is
/// pressed, and then wait with no limit for the console's compiles; here
/// a creation returns at once, so that wait is over at once and the world
/// started 23 s later with the batch still being made. In a run whose
/// list named the batch ([`listed`]) the queue is empty by then, and this
/// returns at once; in a first run the title stands on its loading screen
/// until the batch is made, the count at the top ([`progress`]).
pub fn wait_until_all_made() {
    let began = Instant::now();
    let waiting = WAITING.load(Ordering::Relaxed);
    feeder();
    set_worker_phase(&AT_PHASES, true);
    sync_driver_compiler_priority(true);
    while WAITING.load(Ordering::Relaxed) > 0 {
        std::thread::sleep(Duration::from_millis(50));
    }
    set_worker_phase(&AT_PHASES, false);
    sync_driver_compiler_priority(false);
    super::shed_dxil();
    tracing::info!(
        queued_at_its_start = waiting,
        ms = began.elapsed().as_millis() as u64,
        "pipelines: the title's render phases are built, it was held until every queued pipeline was made"
    );
}

/// Pipelines made of those ever queued (by workers and by title threads).
static FINISHED: AtomicU64 = AtomicU64::new(0);

/// One left the queue made.
fn finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
        say_drained();
    }
}

/// `LARP_HIDE_PIPELINE_BANNER`: hides the top-of-screen "Compiling pipelines"
/// progress banner while keeping startup holding and background compilation intact.
fn hide_pipeline_banner() -> bool {
    static HIDE: OnceLock<bool> = OnceLock::new();
    *HIDE.get_or_init(|| {
        std::env::var("LARP_HIDE_PIPELINE_BANNER").ok().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// Starts the thread that shows the queue's progress across the top of
/// the picture while pipelines are being made, a bar and "made / of" for
/// the batch since the queue was last empty (while the title is held, and
/// later for a batch of [`SHOWN_FROM`] or more), and that ends the hold.
fn progress() {
    /// A batch smaller than this after the hold is not shown: a handful
    /// made in play would flash the bar.
    const SHOWN_FROM: u64 = 10;
    let banner = std::env::var("LARP_PIPELINE_BANNER").unwrap_or_default().trim().to_ascii_lowercase();
    let hide_banner = hide_pipeline_banner() || matches!(banner.as_str(), "off" | "0");
    let startup_only = banner == "startup";
    let spawned = std::thread::Builder::new().name("larp-pipelines-progress".into()).spawn(move || {
        // What was finished when the batch began, and since when the queue is empty.
        let mut batch_from = FINISHED.load(Ordering::Relaxed);
        let mut empty_since: Option<Instant> = None;
        let mut shown: Option<(u64, u64)> = None;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let waiting = WAITING.load(Ordering::Relaxed);
            let made = FINISHED.load(Ordering::Relaxed).saturating_sub(batch_from);
            let of = made + waiting;
            let hold = HOLD.load(Ordering::Relaxed);
            if waiting == 0 {
                let since = *empty_since.get_or_insert_with(Instant::now);
                if hold && LISTED_QUEUED.load(Ordering::Relaxed) && since.elapsed() >= HOLD_EMPTY {
                    end_startup();
                    sync_driver_compiler_priority(false);
                    tracing::info!(
                        made,
                        skipped_with_blob = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
                        manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
                        kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
                        kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
                        preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
                        "pipelines: startup queue drained, switching to steady workers"
                    );
                    super::shed_dxil();
                }
                if !HOLD.load(Ordering::Relaxed) {
                    batch_from = FINISHED.load(Ordering::Relaxed);
                    if shown.take().is_some() {
                        crate::overlay::hide_top();
                    }
                    continue;
                }
            } else {
                empty_since = None;
            }
            let visible = !hide_banner && (hold || (!startup_only && of >= SHOWN_FROM));
            if visible && shown != Some((made, of)) {
                shown = Some((made, of));
                crate::overlay::show_at_top(progress_panel(made, of));
            } else if !visible && shown.take().is_some() {
                crate::overlay::hide_top();
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "pipelines: no thread for their progress, the title is not held at its menu");
        end_startup();
    }
}

/// The progress panel: the count, and a bar under it.
fn progress_panel(made: u64, of: u64) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    const COLUMNS: u16 = 40;
    let count = format!("{made} / {of}");
    let filled = if of == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / of) as u16 };
    Panel {
        columns: COLUMNS,
        rows: vec![
            Row {
                band: Band::Plain,
                spans: vec![
                    Span { column: 0, text: "Compiling pipelines".into(), tone: Tone::Text },
                    Span { column: COLUMNS - count.len() as u16, text: count, tone: Tone::Value },
                ],
            },
            Row {
                band: Band::Meter { parts: vec![(filled, crate::overlay::accent_rgb())], mark: None, thick: 4 },
                spans: Vec::new(),
            },
        ],
    }
}

/// Title pipelines created (with shaders): graphics and mesh, compute.
static CREATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Waits for `p` while frame `frame` has budget left ([`WAIT_BUDGET`]).
///
/// The frame's budget is one for all threads together: a thread that
/// waits takes what is left of it and gives back what it did not use.
/// Counted only when a wait had ended, the budget was one per thread: each
/// of the title's five recording threads began its first wait of a frame
/// with nothing counted yet and waited the whole half second, 2.5 s of
/// waiting in every frame in which pipelines were being made (several runs:
/// "2504 ms waiting for pipelines" in each such frame).
fn wait(p: &Pending, frame: u64) {
    let _zone = larp_tracy::zone!("pipeline: wait in the frame's budget");
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now).
    static SPENT: Mutex<(u64, Duration)> = Mutex::new((u64::MAX, Duration::ZERO));
    let left = {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = WAIT_BUDGET.saturating_sub(spent.1);
        spent.1 += left;
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    // (A graphics pipeline takes a driver well under the budget mostly;
    // one made here can take longer, and the frame's budget is spent then.)
    if !p.computes() && claim(p) {
        make_here(p);
    } else {
        until_made(p, left);
    }
    let waited = started.elapsed().min(left);
    {
        let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            spent.1 = spent.1.saturating_sub(left - waited);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// Where a pipeline stands with the makers.
const NOT_QUEUED: u8 = 0;
/// Listed, or created by the title, and asked for by nothing yet.
const QUEUED: u8 = 1;
/// A draw or dispatch asks for it now ([`ready`]): ahead of the queued.
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How far into the graphics lane [`Queue::pop`] looks for a pipeline
/// whose new shaders no other worker is compiling: a material's variants
/// run to more than 64 in the world's load.
const GRAPHICS_SCAN: usize = 256;

struct Queue {
    /// Compute pipelines, made ahead of the graphics variants: the slowest
    /// to make start with every worker free, not as the last few.
    compute_queued: VecDeque<Arc<Pending>>,
    /// Previously drawn, bake, and cull graphics pipelines (highest graphics
    /// preload priority).
    preload_drawn: VecDeque<Arc<Pending>>,
    /// Depth-only shadow casters (`graphics_no_depth`, `rts == 0`).
    preload_shadows: VecDeque<Arc<Pending>>,
    /// Remaining non-depth-tested graphics pipelines (`graphics_no_depth`).
    preload_other: VecDeque<Arc<Pending>>,
    queued: VecDeque<Arc<Pending>>,
    requested: VecDeque<Arc<Pending>>,
    /// Shaders whose first pipeline is still being made, and by which
    /// worker, until that worker pops again ([`Queue::done`]).
    compiling: Vec<(usize, usize)>,
    bulk_limit: BulkLimit,
}

impl Queue {
    const fn new() -> Self {
        Self {
            compute_queued: VecDeque::new(),
            preload_drawn: VecDeque::new(),
            preload_shadows: VecDeque::new(),
            preload_other: VecDeque::new(),
            queued: VecDeque::new(),
            requested: VecDeque::new(),
            compiling: Vec::new(),
            bulk_limit: BulkLimit::Full,
        }
    }

    /// Worker `worker` made what it popped last.
    fn done(&mut self, worker: usize) {
        self.compiling.retain(|&(w, _)| w != worker);
    }

    // Called under QUEUE immediately before claiming work, including
    // after a wakeup. No sleeping or driver work while holding this lock.
    fn pause_for_memory(&mut self, worker: usize, sample: impl FnOnce() -> Option<(u64, u64)>) -> bool {
        if worker == 0 || (self.requested.is_empty() && self.compute_queued.is_empty()
            && self.preload_drawn.is_empty() && self.preload_shadows.is_empty()
            && self.preload_other.is_empty() && self.queued.is_empty())
        {
            return false;
        }
        let available = sample();
        let next = self.bulk_limit.update(available.map(|(commit, phys)| commit.min(phys)));
        if next != self.bulk_limit {
            self.bulk_limit = next;
            if let Some((commit, phys)) = available
                && next != BulkLimit::Full
            {
                static WARNED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
                if !WARNED[usize::from(next == BulkLimit::Critical)].swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        avail_commit_mb = commit >> 20,
                        avail_phys_mb = phys >> 20,
                        workers = next.slots(usize::MAX),
                        "host pipeline workers: low Windows memory headroom, throttling bulk compile"
                    );
                }
            }
        }
        worker >= next.slots(usize::MAX)
    }

    /// Queues a pipeline, or puts a queued one among those asked for.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        // A worker can release the PSO between queue()'s fast check and this lock.
        if prev >= priority || (priority == QUEUED && p.warmed.load(Ordering::Relaxed)) {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        if priority == REQUESTED {
            self.requested.push_back(p.clone());
        } else if p.computes() {
            self.compute_queued.push_back(p.clone());
        } else {
            match p.preload_tier() {
                TIER_DRAWN => self.preload_drawn.push_back(p.clone()),
                TIER_NO_DEPTH_SHADOW => self.preload_shadows.push_back(p.clone()),
                TIER_NO_DEPTH_OTHER => self.preload_other.push_back(p.clone()),
                _ => self.queued.push_back(p.clone()),
            }
        }
        Some(prev == NOT_QUEUED)
    }

    fn begin(&mut self, worker: usize, p: &Pending) {
        for (key, started) in p.stage_keys() {
            // The queue lock serializes first use. Only a quad pixel
            // program has the low bit set in its stage key.
            let mask = 1 << (key & 1);
            let seen = started.load(Ordering::Relaxed);
            if seen & mask == 0 {
                started.store(seen | mask, Ordering::Relaxed);
                self.compiling.push((worker, key));
            }
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
    }

    fn pop_requested(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        let p = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED)?;
        self.begin(worker, &p);
        Some(p)
    }

    fn pop(&mut self, worker: usize) -> Option<Arc<Pending>> {
        self.done(worker);
        // A requested entry can have been claimed by a title thread ([`claim`]).
        let requested = std::iter::from_fn(|| self.requested.pop_front())
            .find(|p| p.queue_state.load(Ordering::Relaxed) == REQUESTED);
        // Compute pipelines ahead of graphics preloads (drawn -> rts=0 shadows
        // -> other graphics_no_depth -> async depth-tested geometry), using
        // lookahead to avoid compiling the same brand-new shader on two workers.
        let p = requested
            .or_else(|| {
                std::iter::from_fn(|| self.compute_queued.pop_front())
                    .find(|p| p.queue_state.load(Ordering::Relaxed) == QUEUED)
            })
            .or_else(|| Self::pop_from_graphics(&mut self.preload_drawn, &self.compiling))
            .or_else(|| Self::pop_from_graphics(&mut self.preload_shadows, &self.compiling))
            .or_else(|| Self::pop_from_graphics(&mut self.preload_other, &self.compiling))
            .or_else(|| Self::pop_from_graphics(&mut self.queued, &self.compiling))?;
        self.begin(worker, &p);
        Some(p)
    }

    /// The first queued graphics pipeline in `lane` none of whose shaders
    /// another worker is compiling for the first time, within [`GRAPHICS_SCAN`]
    /// of the front; else the front one (larpcity/larp#4434: -14% cold CPU).
    fn pop_from_graphics(
        lane: &mut VecDeque<Arc<Pending>>,
        compiling: &[(usize, usize)],
    ) -> Option<Arc<Pending>> {
        while lane.front().is_some_and(|p| p.queue_state.load(Ordering::Relaxed) != QUEUED) {
            lane.pop_front();
        }
        let at = if compiling.is_empty() {
            0
        } else {
            lane.iter()
                .take(GRAPHICS_SCAN)
                .position(|p| {
                    p.queue_state.load(Ordering::Relaxed) == QUEUED
                        && !p.stage_keys().any(|(k, _)| compiling.iter().any(|&(_, c)| c == k))
                })
                .unwrap_or(0)
        };
        lane.remove(at)
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());

// A shared notify_one can wake a worker that cannot take the only queued PSO.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Any,
    Requested,
    Parked,
}

impl Work {
    fn for_worker(worker: usize, cap: usize, requested_cap: usize, bulk: bool) -> Self {
        if bulk || worker < cap {
            Self::Any
        } else if worker < requested_cap {
            Self::Requested
        } else {
            Self::Parked
        }
    }

    fn wake_targets(priority: u8) -> &'static [Self] {
        if priority == REQUESTED {
            &[Self::Any, Self::Requested]
        } else {
            &[Self::Any]
        }
    }

    fn signal(self) -> &'static Condvar {
        static AVAILABLE: [Condvar; 3] = [const { Condvar::new() }; 3];
        &AVAILABLE[self as usize]
    }
}

fn set_worker_phase(flag: &AtomicBool, active: bool) {
    // Reclassify sleepers under the same lock as the eligibility check and wait.
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(active, Ordering::Relaxed);
    if !bulk_building() {
        queue.bulk_limit = BulkLimit::Full;
    }
    for work in [Work::Any, Work::Requested, Work::Parked] {
        work.signal().notify_all();
    }
}

/// When all spawns failed, a draw must still serialize with a warm-up's
/// decision to release. Either the producer sees the request and keeps its
/// result, or the draw claims the released pipeline here. Drop the guard
/// before making it, since the release path also locks QUEUE.
fn claim_without_workers(p: &Pending, priority: u8) -> bool {
    let _queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if p.queue_state.load(Ordering::Relaxed) != NOT_QUEUED
        || (priority == QUEUED && p.warmed.load(Ordering::Relaxed))
    {
        return false;
    }
    p.queue_state.store(MAKING, Ordering::Relaxed);
    true
}

/// Queues `p`, or puts it ahead of the queued for a draw that asks. Queue
/// changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    // An ask looks under the lock ([`Queue::push`]): a worker may be about
    // to release the pipeline it is making ([`Pending::make`]).
    if priority != REQUESTED && p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if claim_without_workers(p, priority) {
            p.make_caught();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        for work in Work::wake_targets(priority) {
            work.signal().notify_one();
        }
    }
}

/// How many pipeline workers may run concurrently during active gameplay
/// (`!bulk_building()`): `(logical / 6).clamp(1, 3)` (MiniXS #501 — 2 on 6C/12T),
/// overrideable via `LARP_IN_WORLD_PIPELINE_WORKERS`.
fn in_world_worker_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let default = (logical / 6).clamp(1, 3);
        let cap = std::env::var("LARP_IN_WORLD_PIPELINE_WORKERS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.max(1))
            .unwrap_or(default);
        tracing::info!(in_world_cap = cap, logical, "host pipeline workers: in-world concurrency cap");
        cap
    })
}

fn in_world_requested_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        (logical / 3).clamp(2, 3).max(in_world_worker_cap())
    })
}

/// Whether burst worker `index` leaves once startup compilation ends
/// (`index >= steady && !holding`).
fn leaves(index: usize, steady: usize, holding: bool) -> bool {
    index >= steady && !holding
}

fn next(worker: usize, steady: usize) -> Option<Arc<Pending>> {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let cap = in_world_worker_cap();
    let req_cap = in_world_requested_cap();
    loop {
        if leaves(worker, steady, startup_active()) {
            queue.done(worker);
            return None;
        }
        let bulk = bulk_building();
        if bulk && queue.pause_for_memory(worker, avail_memory_headroom) {
            queue.done(worker);
            // Hand the wake to another eligible worker before parking. Worker
            // zero always drains, even if this was the only job enqueued.
            Work::Any.signal().notify_one();
            queue = Work::Parked.signal().wait_timeout(queue, Duration::from_millis(100))
                .unwrap_or_else(|e| e.into_inner()).0;
            continue;
        }
        let work = Work::for_worker(worker, cap, req_cap, bulk);
        let popped = match work {
            Work::Any => queue.pop(worker),
            Work::Requested => queue.pop_requested(worker),
            Work::Parked => {
                queue.done(worker);
                None
            }
        };
        if let Some(p) = popped {
            return Some(p);
        }
        queue = work.signal().wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

fn memory_status() -> Option<MemoryStatusEx> {
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut mem = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: valid initialized MEMORYSTATUSEX with dw_length == 64.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem)
}

/// Installed physical RAM in GiB (rounded down), or `None` if unavailable.
fn total_ram_gib() -> Option<u64> {
    memory_status().filter(|m| m.ull_total_phys > 0).map(|m| m.ull_total_phys >> 30)
}

// vodka-rdna 830c64b / 66a9a94 and VGLALALA/vodka-rdna #27. The breakable-glass
// prepass crashes amdxc64 on RX 9000, but omitting it can cause black or
// flickering car glass on RX 6000/7000. Offline and live PSOs share this gate.
static GLASS_SAFE: AtomicBool = AtomicBool::new(false);

/// Called for the selected AMD adapter before starting pipeline workers.
pub(crate) fn set_glass_safe_device(device: u32) {
    GLASS_SAFE.store(glass_safe_device(device), Ordering::Relaxed);
}

fn glass_safe_device(device: u32) -> bool {
    // Radeon RX display IDs from pciutils/pciids (vendor 1002). The surrounding
    // range also contains USB controllers and Instinct accelerators.
    matches!(
        device,
        0x73A5 | 0x73AF | 0x73BF // Navi 21
        | 0x73DF // Navi 22
        | 0x73EF | 0x73FF // Navi 23
        | 0x7424 | 0x743F // Navi 24
        | 0x744C // Navi 31
        | 0x747E // Navi 32
        | 0x73F0 | 0x7480 | 0x7483 | 0x7499 | 0x749F // Navi 33
    )
}

fn glass_override(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    }
}

pub(crate) fn left_out_on_amd(hash: &str) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    skip_glass(
        hash,
        larp_shader::emit::host_is_amd(),
        GLASS_SAFE.load(Ordering::Relaxed),
        *ASKED.get_or_init(|| glass_override(std::env::var("LARP_AMD_GLASS_PREPASS").ok().as_deref())),
    )
}

fn skip_glass(hash: &str, amd: bool, safe: bool, asked: Option<bool>) -> bool {
    amd && !asked.unwrap_or(safe) && hash.eq_ignore_ascii_case("cad3ecfdcdcf2a7d")
}

/// The most pipeline workers a PC's physical memory lets compile concurrently
/// (~400–600 MB driver working set each; 32 GiB capped at 8 so PCs with
/// background apps open do not exhaust physical RAM and thrash the pagefile, #239).
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 8,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

/// Steady worker count: three quarters of logical processors, capped by RAM.
fn default_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    (logical * 3 / 4).clamp(2, 24).min(memory_cap(ram_gib)).max(2)
}

/// Startup menu-hold burst worker count: up to 100% of logical processors
/// (capped at 24 and by RAM) while the title waits at its menu; extra workers
/// past `steady` exit once the hold ends (`larpcity/larp`).
fn hold_workers_for(logical: usize, ram_gib: Option<u64>) -> usize {
    logical.clamp(2, 24).min(memory_cap(ram_gib)).max(default_workers_for(logical, ram_gib))
}

// AMD's driver compiler can crash with more than eight jobs in flight
// (larp #208). Keep explicit overrides and the lower memory caps.
fn worker_limits(logical: usize, ram_gib: Option<u64>, asked: Option<usize>, amd: bool) -> (usize, usize) {
    if let Some(n) = asked {
        return (n, n);
    }
    let cap = if amd { 8 } else { usize::MAX };
    (default_workers_for(logical, ram_gib).min(cap), hold_workers_for(logical, ram_gib).min(cap))
}

/// Free physical RAM each pipeline worker is sized for at the start
/// ([`fit_to_free_ram`]): a translation and the driver's compile, with the
/// title loading alongside (#244: 8 workers on a 32 GiB PC still ran it
/// out of physical RAM).
const PHYS_PER_WORKER: u64 = 3 << 29;

/// `(steady, while_held)` worker counts fitted to `avail_phys` bytes of free
/// physical RAM at the start: one per [`PHYS_PER_WORKER`] at most, never
/// under [`THROTTLED_WORKERS`] (nor over the counts given); as given when
/// it is not known.
fn fit_to_free_ram(counts: (usize, usize), avail_phys: Option<u64>) -> (usize, usize) {
    let (steady, while_held) = counts;
    let Some(avail) = avail_phys else {
        return counts;
    };
    let cap = usize::try_from(avail / PHYS_PER_WORKER).unwrap_or(usize::MAX).max(THROTTLED_WORKERS);
    (steady.min(cap), while_held.min(cap))
}

/// How many workers make pipelines: returns `(steady, while_held)`.
/// `LARP_PIPELINE_WORKERS` (or `LARP_PRELOAD_THREADS` / `LARP_PRELOAD_CPU`:
/// `low`, `medium`, `high`, `max`, or a number) overrides both counts.
fn worker_count() -> (usize, usize) {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let ram_gib = total_ram_gib();
    let env_val = std::env::var("LARP_PIPELINE_WORKERS")
        .or_else(|_| std::env::var("LARP_PRELOAD_THREADS"))
        .or_else(|_| std::env::var("LARP_PRELOAD_CPU"))
        .ok();
    let asked = match env_val.as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("low") => Some((logical / 4).max(1)),
        Some("medium" | "med") => Some((logical / 2).max(2)),
        Some("high") => Some((logical * 3 / 4).clamp(2, 24)),
        Some("max" | "full") => Some(logical.clamp(2, 32)),
        Some(n) => n.parse::<usize>().ok().map(|v| v.clamp(1, 32)),
        None => None,
    };
    let limits = worker_limits(logical, ram_gib, asked, larp_shader::emit::host_is_amd());
    let avail_phys = memory_status().map(|m| m.ull_avail_phys);
    let (steady, while_held) = if asked.is_some() { limits } else { fit_to_free_ram(limits, avail_phys) };
    let workers = std::env::var("LARP_IN_WORLD_PIPELINE_WORKERS")
        .ok().and_then(|n| n.trim().parse::<usize>().ok())
        .map_or(steady, |n| n.clamp(1, while_held.max(1)));
    tracing::info!(
        workers, while_held, logical, ram_gib = ?ram_gib, avail_phys_mb = ?avail_phys.map(|b| b >> 20),
        "host pipeline workers: started"
    );
    (workers, while_held)
}

/// Tightest of Windows virtual commit headroom (`ullAvailPageFile`) and
/// physical free RAM (`ullAvailPhys`): monitoring both prevents high-core
/// compile bursts from exhausting physical RAM and disk-thrashing a System
/// Managed pagefile while virtual commit still looks healthy (#239).
pub(super) fn avail_memory_headroom() -> Option<(u64, u64)> {
    memory_status().map(|m| (m.ull_avail_page_file, m.ull_avail_phys))
}

const CRITICAL_BYTES: u64 = 1 << 30;
const COMMIT_LOW_BYTES: u64 = 2 << 30;
const RESUME_BYTES: u64 = 3 << 30;
const THROTTLED_WORKERS: usize = 2;

// #244: two workers still exhausted physical memory. Limit new starts
// without suspending a job after it has already left the queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BulkLimit {
    Full,
    Low,
    Critical,
}

impl BulkLimit {
    fn update(self, headroom: Option<u64>) -> Self {
        match headroom {
            Some(n) if n < CRITICAL_BYTES || (self == Self::Critical && n < COMMIT_LOW_BYTES) => Self::Critical,
            Some(n) if n < COMMIT_LOW_BYTES || (self != Self::Full && n < RESUME_BYTES) => Self::Low,
            _ => Self::Full,
        }
    }

    fn slots(self, max_threads: usize) -> usize {
        let max = max_threads.max(1);
        match self {
            Self::Full => max,
            Self::Low => max.min(THROTTLED_WORKERS),
            Self::Critical => 1,
        }
    }
}

/// The offline pool polls before each admission. Use the same entry thresholds
/// as the live queue, without carrying hysteresis between independent runs.
pub(crate) fn effective_compile_slots(max_threads: usize, headroom: Option<u64>) -> usize {
    BulkLimit::Full.update(headroom).slots(max_threads)
}

/// Whether bulk startup/loading pipeline compilation is active (menu hold or
/// render-phase wait, before gameplay). During bulk builds workers run at
/// normal priority so Alt-Tabbing to another app (like a browser) does not
/// starve or EcoQoS-throttle compilation; during gameplay they drop back to
/// below-normal so stray compiles never preempt title render/audio threads.
/// The blob writers follow it too (`super::blobs`).
pub(super) fn bulk_building() -> bool {
    HOLD.load(Ordering::Relaxed) || AT_PHASES.load(Ordering::Relaxed)
}

/// Keeps a pipeline worker (or a blob writer, `super::blobs`) at
/// `THREAD_PRIORITY_NORMAL` during bulk startup /
/// loading builds (`bulk == true`) and `THREAD_PRIORITY_BELOW_NORMAL` during
/// gameplay (`bulk == false`), avoiding redundant syscalls in steady state.
pub(super) fn sync_worker_priority(bulk: bool, current_bulk: &mut Option<bool>) {
    if *current_bulk == Some(bulk) {
        return;
    }
    *current_bulk = Some(bulk);
    // SAFETY: a plain call on our own thread.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_NORMAL,
        };
        let prio = if bulk { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_BELOW_NORMAL };
        let _ = SetThreadPriority(GetCurrentThread(), prio);
    }
    crate::host::background_thread(!bulk);
}

/// Opt-in driver shader compiler thread throttling (`LARP_THROTTLE_NV_COMPILER=1`).
/// Disabled by default: lowering `"D3D Background Thread 0..N"` below `NORMAL`
/// causes multi-second priority-inversion stalls whenever `larp-list-*` waits
/// synchronously inside `CreateGraphicsPipelineState`.
fn sync_driver_compiler_priority(bulk: bool) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var("LARP_THROTTLE_NV_COMPILER")
            .is_ok_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("on"))
    }) {
        return;
    }
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        use std::collections::HashMap;
        use std::ffi::c_void;
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE, LocalFree};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First,
            Thread32Next,
        };
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleA;
        use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
        use windows_sys::Win32::System::Threading::{
            GetCurrentProcess, GetCurrentProcessId, OpenThread, SetThreadPriority,
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
            THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
        };

        #[link(name = "ntdll", kind = "raw-dylib")]
        unsafe extern "system" {
            fn NtQueryInformationThread(
                thread: *mut c_void,
                class: u32,
                info: *mut c_void,
                len: u32,
                ret_len: *mut u32,
            ) -> i32;
        }

        #[link(name = "kernelbase", kind = "raw-dylib")]
        unsafe extern "system" {
            fn GetThreadDescription(thread: *mut c_void, description: *mut *mut u16) -> i32;
        }

        // Throttle periodic sweeps to at most once every 5s when the state didn't change.
        static LAST_STATE: AtomicU8 = AtomicU8::new(u8::MAX);
        static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);
        static LAST_CHANGED: AtomicUsize = AtomicUsize::new(0);
        static START: OnceLock<Instant> = OnceLock::new();
        let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
        let want_state = u8::from(bulk);
        let prev_state = LAST_STATE.load(Ordering::Relaxed);
        let prev_ms = LAST_SWEEP_MS.load(Ordering::Relaxed);
        if prev_state == want_state && now_ms.saturating_sub(prev_ms) < 5_000 {
            return;
        }
        LAST_SWEEP_MS.store(now_ms, Ordering::Relaxed);
        LAST_STATE.store(want_state, Ordering::Relaxed);

        let module_range = |name: &std::ffi::CStr| -> Option<(usize, usize)> {
            // SAFETY: querying module bounds in our own process.
            unsafe {
                let h = GetModuleHandleA(name.as_ptr().cast());
                if h.is_null() {
                    return None;
                }
                let mut mi: MODULEINFO = std::mem::zeroed();
                if K32GetModuleInformation(
                    GetCurrentProcess(),
                    h,
                    &mut mi,
                    size_of::<MODULEINFO>() as u32,
                ) == 0
                {
                    return None;
                }
                let base = mi.lpBaseOfDll as usize;
                Some((base, base.saturating_add(mi.SizeOfImage as usize)))
            }
        };

        let nvcomp = module_range(c"nvgpucomp64.dll");
        let nvwgf = module_range(c"nvwgf2umx.dll");

        // Enumerate all threads belonging to our own process via ToolHelp32.
        let me = unsafe { GetCurrentProcessId() };
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return;
        }
        let mut tids: Vec<u32> = Vec::with_capacity(128);
        let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        if unsafe { Thread32First(snap, &mut entry) } != 0 {
            loop {
                if entry.th32OwnerProcessID == me && entry.th32ThreadID != 0 {
                    tids.push(entry.th32ThreadID);
                }
                entry.dwSize = size_of::<THREADENTRY32>() as u32;
                if unsafe { Thread32Next(snap, &mut entry) } == 0 {
                    break;
                }
            }
        }
        unsafe { CloseHandle(snap) };

        // UTF-16 prefix for "D3D Background Thread" (D3D12Core.dll background shader compiler pool).
        const D3D_BG_PREFIX: &[u16] = &[
            b'D' as u16, b'3' as u16, b'D' as u16, b' ' as u16,
            b'B' as u16, b'a' as u16, b'c' as u16, b'k' as u16,
            b'g' as u16, b'r' as u16, b'o' as u16, b'u' as u16,
            b'n' as u16, b'd' as u16, b' ' as u16, b'T' as u16,
            b'h' as u16, b'r' as u16, b'e' as u16, b'a' as u16,
            b'd' as u16,
        ];

        // Inspect thread descriptions ("D3D Background Thread *") and Win32 start addresses.
        const THREAD_QUERY_SET_WIN32_START_ADDRESS: u32 = 9;
        let mut direct_targets: Vec<u32> = Vec::new();
        let mut d3d_bg_count = 0usize;
        let mut nvwgf_by_start: HashMap<usize, Vec<u32>> = HashMap::new();
        for tid in tids {
            // SAFETY: querying description and start address of a thread in our own process.
            let h = unsafe { OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid) };
            if h.is_null() {
                continue;
            }
            let mut desc_ptr: *mut u16 = std::ptr::null_mut();
            let mut matched_desc = false;
            if unsafe { GetThreadDescription(h, &mut desc_ptr) } >= 0 && !desc_ptr.is_null() {
                // SAFETY: GetThreadDescription returns a NUL-terminated UTF-16 string.
                unsafe {
                    let mut len = 0usize;
                    while len < D3D_BG_PREFIX.len() && *desc_ptr.add(len) != 0 {
                        len += 1;
                    }
                    if len == D3D_BG_PREFIX.len()
                        && std::slice::from_raw_parts(desc_ptr, len) == D3D_BG_PREFIX
                    {
                        matched_desc = true;
                    }
                    LocalFree(desc_ptr.cast());
                }
            }
            if matched_desc {
                unsafe { CloseHandle(h) };
                direct_targets.push(tid);
                d3d_bg_count += 1;
                continue;
            }
            let mut start_addr = 0usize;
            let st = unsafe {
                NtQueryInformationThread(
                    h,
                    THREAD_QUERY_SET_WIN32_START_ADDRESS,
                    (&raw mut start_addr).cast(),
                    size_of::<usize>() as u32,
                    std::ptr::null_mut(),
                )
            };
            unsafe { CloseHandle(h) };
            if st < 0 || start_addr == 0 {
                continue;
            }
            if nvcomp.is_some_and(|(lo, hi)| start_addr >= lo && start_addr < hi) {
                direct_targets.push(tid);
            } else if nvwgf.is_some_and(|(lo, hi)| start_addr >= lo && start_addr < hi) {
                nvwgf_by_start.entry(start_addr).or_default().push(tid);
            }
        }
        for (_addr, group) in nvwgf_by_start {
            if group.len() >= 3 {
                direct_targets.extend(group);
            }
        }
        if direct_targets.is_empty() {
            return;
        }
        static IN_WORLD_PRIO: OnceLock<i32> = OnceLock::new();
        let in_world_prio = *IN_WORLD_PRIO.get_or_init(|| {
            std::env::var("LARP_NV_COMPILER_PRIO")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .map(|p| p.clamp(-15, 0))
                .unwrap_or(THREAD_PRIORITY_BELOW_NORMAL)
        });
        let target_prio = if bulk { THREAD_PRIORITY_NORMAL } else { in_world_prio };
        let mut changed = 0usize;
        for tid in direct_targets {
            let h = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid) };
            if !h.is_null() {
                if unsafe { SetThreadPriority(h, target_prio) } != 0 {
                    changed += 1;
                }
                unsafe { CloseHandle(h) };
            }
        }
        let prev_changed = LAST_CHANGED.swap(changed, Ordering::Relaxed);
        if changed > 0 && (prev_state != want_state || prev_changed != changed) {
            tracing::info!(
                threads = changed,
                d3d_bg = d3d_bg_count,
                bulk,
                priority = target_prio,
                "D3D12/NVIDIA driver shader compiler pool priority adjusted"
            );
        }
    }
}

/// Starts the workers ([`worker_count`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut started = 0;
        // A cold, lazy run can queue its first pipeline before translation
        // or manifest loading has probed the adapter.
        let _ = crate::host::host();
        let (steady, while_held) = worker_count();
        let prebind_on_worker = prebind::enabled();
        for _ in 0..while_held {
            // Failed spawns must not leave a hole at worker zero, the only
            // worker guaranteed to drain under critical memory pressure.
            let i = started;
            WORKERS.fetch_add(1, Ordering::Relaxed);
            let spawned = super::worker_builder()
                .name(format!("larp-pipelines-{i}"))
                .spawn(move || {
                    crate::host::disable_thread_power_throttling();
                    // Its blobs wait for room in the writers' queue; a
                    // title thread's do not (`super::blobs::queue`).
                    super::blobs::waits_for_room();
                    let mut current_bulk = None;
                    sync_worker_priority(bulk_building(), &mut current_bulk);
                    loop {
                        if leaves(i, steady, startup_active()) {
                            QUEUE.lock().unwrap_or_else(|e| e.into_inner()).done(i);
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        }
                        let bulk = bulk_building();
                        sync_worker_priority(bulk, &mut current_bulk);
                        if !bulk {
                            sync_driver_compiler_priority(false);
                        }
                        let asked = Instant::now();
                        let Some(p) = next(i, steady) else {
                            WORKERS.fetch_sub(1, Ordering::Relaxed);
                            return;
                        };
                        worker_makes(&p, asked, |p| p.make(prebind_on_worker));
                    }
                });
            if let Err(e) = spawned {
                WORKERS.fetch_sub(1, Ordering::Relaxed);
                tracing::warn!(error = %e, "host pipeline workers: one not started");
            } else {
                started += 1;
            }
        }
        started != 0
    })
}

/// A worker makes `p`, which it asked for at `asked` ([`next`]), and counts
/// it: also when `make` ([`Pending::make`]; a parameter for the tests)
/// panics, so that the worker goes on to the next one with nothing left
/// counted as busy or waiting ([`Pending::make_with`]).
fn worker_makes(p: &Pending, asked: Instant, make: impl FnOnce(&Pending)) {
    let began = Instant::now();
    BUSY.fetch_add(1, Ordering::Relaxed);
    p.make_with(make);
    BUSY.fetch_sub(1, Ordering::Relaxed);
    let ns = |d: Duration| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX);
    WORKER_NS[0].fetch_add(ns(began - asked), Ordering::Relaxed);
    WORKER_NS[1].fetch_add(ns(began.elapsed()), Ordering::Relaxed);
    finished();
}

/// The workers' time since the start, in ns: waiting for a pipeline to
/// make, and making them (of which the translations' and the host's are
/// `TRANSLATION_NS` and the blobs' counts). Read by [`say_drained`].
static WORKER_NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: the "host pipelines: all made" line, after
/// a batch of 10 or more.
fn say_drained() {
    use super::blobs::{LOADED, MADE};
    let peak = PEAK.swap(0, Ordering::Relaxed);
    if peak >= 10 {
        super::shed_dxil();
        tracing::debug!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            made_by_title_threads = MADE_HERE.load(Ordering::Relaxed),
            kept_for_draws = KEPT_FOR_DRAWS.load(Ordering::Relaxed),
            kept_preloaded = KEPT_PRELOADED.load(Ordering::Relaxed),
            preload_ram_skipped = PRELOAD_RAM_SKIPPED.load(Ordering::Relaxed),
            kept_compute = KEPT_COMPUTE.load(Ordering::Relaxed),
            released_unasked = RELEASED.load(Ordering::Relaxed),
            not_made_blob_on_disk = super::blobs::PASSED_OVER.load(Ordering::Relaxed),
            manifest_skipped = super::manifest::SKIPPED.load(Ordering::Relaxed),
            lasting_waits_kept = KEPT[0].load(Ordering::Relaxed),
            lasting_waits_lost = KEPT[1].load(Ordering::Relaxed),
            lasting_wait_ms = KEPT_MS.load(Ordering::Relaxed),
            created_graphics = CREATED[0].load(Ordering::Relaxed),
            created_compute = CREATED[1].load(Ordering::Relaxed),
            short_wait_episodes = SHORT[0].load(Ordering::Relaxed),
            short_wait_episode_ms = SHORT[1].load(Ordering::Relaxed),
            watchdog_feeds = FEEDS.load(Ordering::Relaxed),
            resident_gb = format_args!("{:.1}", crate::host::private_resident() as f64 / 1e9),
            workers_waiting_s = WORKER_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            workers_making_s = WORKER_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            translating_s = super::TRANSLATION_NS[0].load(Ordering::Relaxed) / 1_000_000_000,
            waiting_for_translations_s =
                super::TRANSLATION_NS[1].load(Ordering::Relaxed) / 1_000_000_000,
            "host pipelines: all made"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amd_pipeline_exceptions_are_narrow_and_overridable() {
        assert_eq!(worker_limits(32, Some(128), None, true), (8, 8));
        assert_eq!(worker_limits(32, Some(128), None, false), (24, 24));
        assert_eq!(worker_limits(32, Some(16), None, true), (4, 4));
        assert_eq!(worker_limits(32, Some(128), Some(12), true), (12, 12));
    }

    #[test]
    fn glass_prepass_defaults_to_known_radeon_rx_devices() {
        for id in [0x73BF, 0x73DF, 0x73EF, 0x743F, 0x744C, 0x747E, 0x7480, 0x73F0] {
            assert!(glass_safe_device(id), "{id:#06x}");
        }
        // Unset, APU, RDNA 1, USB, Instinct, unknown, RX 9070 and RX 9060.
        for id in [0, 0x164E, 0x731F, 0x73A4, 0x7408, 0x74A1, 0x74FF, 0x7550, 0x7590] {
            assert!(!glass_safe_device(id), "{id:#06x}");
        }
    }

    #[test]
    fn glass_prepass_overrides_only_affect_the_amd_glass_shader() {
        let glass = "CAD3ECFDCDCF2A7D";
        for value in [None, Some(""), Some("invalid")] {
            let asked = glass_override(value);
            assert!(skip_glass(glass, true, false, asked));
            assert!(!skip_glass(glass, true, true, asked));
        }
        for safe in [false, true] {
            let force_off = glass_override(Some(" 0 "));
            assert!(skip_glass(glass, true, safe, force_off));
            assert!(!skip_glass(glass, true, safe, glass_override(Some(" 1 "))));
            assert!(!skip_glass(glass, false, safe, force_off));
            assert!(!skip_glass("cad3ecfdcdcf2a7e", true, safe, force_off));
        }
    }

    const GIB: u64 = 1 << 30;

    #[cfg(panic = "unwind")]
    #[test]
    fn a_make_that_panics_wakes_waiters_and_the_same_worker_runs_the_next_job() {
        let first = Arc::new(Pending::new(Vec::new(), None));
        let second = Pending::new(Vec::new(), None);
        first.queue_state.store(MAKING, Ordering::Relaxed);
        second.queue_state.store(MAKING, Ordering::Relaxed);
        let before = FINISHED.load(Ordering::Relaxed);
        WAITING.fetch_add(2, Ordering::Relaxed);
        let waiting = first.clone();
        let (ready, registered) = std::sync::mpsc::sync_channel(0);
        let waiter = std::thread::spawn(move || {
            let _waiter = DoneWaiter::enter();
            let mut guard = DONE.0.lock().unwrap_or_else(|e| e.into_inner());
            let deadline = Instant::now() + Duration::from_secs(5);
            ready.send(()).unwrap();
            loop {
                let remaining = deadline.checked_duration_since(Instant::now()).expect("waiter deadline");
                let (next, timeout) = DONE.1.wait_timeout(guard, remaining).unwrap_or_else(|e| e.into_inner());
                // A late predicate check alone would pass if nobody notified us.
                assert!(!timeout.timed_out(), "pipeline completion did not wake its waiter");
                guard = next;
                if waiting.made.get().is_some() {
                    break;
                }
            }
            assert!(matches!(waiting.made.get(), Some(None)));
        });
        registered.recv_timeout(Duration::from_secs(5)).unwrap();
        // Ensure the waiter actually released the lock to sleep.
        drop(DONE.0.lock().unwrap_or_else(|e| e.into_inner()));
        worker_makes(&first, Instant::now(), |_| {
            super::super::blobs::unless_on_disk(true, || panic!("index out of bounds in translation"));
        });
        waiter.join().unwrap();
        assert_eq!(WAITING.load(Ordering::Relaxed), 1);
        assert_eq!(BUSY.load(Ordering::Relaxed), 0);
        assert_eq!(first.queue_state.load(Ordering::Relaxed), MAKING);
        assert!(peek(&first).is_none());
        worker_makes(&second, Instant::now(), |p| {
            let _ = p.made.set(None);
        });
        assert!(matches!(second.made.get(), Some(None)));
        assert_eq!(WAITING.load(Ordering::Relaxed), 0);
        assert_eq!(BUSY.load(Ordering::Relaxed), 0);
        assert_eq!(FINISHED.load(Ordering::Relaxed), before + 2);
    }

    #[test]
    fn fallback_claim_preserves_draws_on_either_side_of_warm_release() {
        // The producer released first. A late preload must not resurrect
        // the work, but a draw must still be able to take it exactly once.
        let released = Pending::new(Vec::new(), None);
        assert!(claim_without_workers(&released, QUEUED));
        assert!(released.release_if_unasked());
        assert!(!claim_without_workers(&released, QUEUED));
        assert_eq!(released.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        released.asked.store(0, Ordering::Relaxed);
        assert!(claim_without_workers(&released, REQUESTED));
        assert!(!claim_without_workers(&released, REQUESTED));

        // The draw arrived first. The producer retains the answer, so no
        // other caller takes or releases this pipeline.
        let asked = Pending::new(Vec::new(), None);
        assert!(claim_without_workers(&asked, QUEUED));
        asked.asked.store(0, Ordering::Relaxed);
        assert!(!claim_without_workers(&asked, REQUESTED));
        assert!(!asked.release_if_unasked());
        assert_eq!(asked.queue_state.load(Ordering::Relaxed), MAKING);
        assert!(!asked.warmed.load(Ordering::Relaxed));
    }

    #[test]
    fn replay_and_title_creation_share_one_queue_entry_until_a_draw() {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        p.mark_preload_drawn();
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        assert_eq!(queue.push(&p, QUEUED), None);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(p.release_if_unasked());
        assert_eq!(queue.push(&p, QUEUED), None);
        assert_eq!(queue.push(&p, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        assert!(queue.pop(0).is_none());
    }

    #[test]
    fn wake_targets_match_worker_eligibility() {
        for bulk in [false, true] {
            for worker in 0..8 {
                let waiting = Work::for_worker(worker, 2, 3, bulk).signal();
                let notified = |priority| {
                    Work::wake_targets(priority)
                        .iter()
                        .any(|work| std::ptr::eq(work.signal(), waiting))
                };
                assert_eq!(notified(QUEUED), bulk || worker < 2);
                assert_eq!(notified(REQUESTED), bulk || worker < 3);
            }
        }
    }

    #[test]
    fn selective_startup_keeps_blocking_dispatches_and_draw_history() {
        assert!(preload_on_creation(true, true, TIER_NONE));
        assert!(preload_on_creation(true, false, TIER_DRAWN));
        for tier in [TIER_NONE, TIER_NO_DEPTH_SHADOW, TIER_NO_DEPTH_OTHER] {
            assert!(!preload_on_creation(true, false, tier));
            assert!(preload_on_creation(false, false, tier));
        }
    }

    #[test]
    fn broad_graphics_retention_requires_an_explicit_request() {
        for raw in ["", "auto", "off", "0", "unknown"] {
            assert!(retention(raw) == Retention::Default);
        }
        assert!(retention(" BASE ") == Retention::Base);
        assert!(retention("all") == Retention::All);
    }

    #[test]
    fn extra_retention_floor_rejects_unsafe_or_overflowing_values() {
        for raw in [None, Some("off"), Some("0"), Some("2047"), Some("18446744073709551615")] {
            assert_eq!(retention_floor(raw), 4 * GIB);
        }
        assert_eq!(retention_floor(Some(" 2560 ")), 2560 << 20);
        assert_eq!(retention_floor(Some("8192")), 8 * GIB);
    }

    #[test]
    fn extra_retention_recovers_only_after_both_memory_limits_clear_the_band() {
        let floor = 4 * GIB;
        let resume = floor + (512 << 20);
        let mut checks = RetentionChecks::default();
        for low in [None, Some((floor - 1, resume)), Some((resume, floor - 1))] {
            assert!(checks.allows(floor, || Some((floor, floor))));
            assert!(!checks.allows(floor, || low));
            for sample in [(resume - 1, resume), (resume, resume - 1), (resume, resume)] {
                for _ in 1..64 {
                    assert!(!checks.allows(floor, || panic!("early recovery check")));
                }
                assert_eq!(checks.allows(floor, || Some(sample)), sample == (resume, resume));
            }
            for _ in 1..32 {
                assert!(checks.allows(floor, || panic!("early headroom check")));
            }
        }
    }

    #[test]
    fn offline_compile_slots_follow_the_bulk_throttle() {
        // Not known, or at the throttle's line and over: every thread.
        assert_eq!(effective_compile_slots(24, None), 24);
        assert_eq!(effective_compile_slots(24, Some(64 * GIB)), 24);
        assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES)), 24);
        // Under it: as many as a throttled run keeps compiling.
        assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES - 1)), THROTTLED_WORKERS);
        assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES)), THROTTLED_WORKERS);
        assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES - 1)), 1);
        assert_eq!(effective_compile_slots(24, Some(0)), 1);
        // Never more than asked, never none.
        assert_eq!(effective_compile_slots(1, Some(0)), 1);
        assert_eq!(effective_compile_slots(0, None), 1);
        assert_eq!(effective_compile_slots(0, Some(0)), 1);
    }

    #[test]
    fn queue_tracks_each_shared_shader_once_and_quad_pixels_separately() {
        let shader = |stage: &'static str| {
            Arc::new(Shader {
                stage,
                hash: stage.to_owned(),
                cull: false,
                container: Vec::new(),
                builder_spilled: OnceLock::new(),
                compile_started: Default::default(),
                translated: OnceLock::new(),
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
            })
        };
        let vertex = shader("vertex");
        let pixel = shader("pixel");
        let base = Arc::new(Pending::new(vec![vertex, pixel.clone()], None));
        let shared = Arc::new(Pending::new(base.shaders.clone(), None));
        let other = Arc::new(Pending::new(vec![shader("vertex")], None));
        let quad = Arc::new(Pending::quad_of(&base));
        let mut queue = Queue::new();
        for p in [&base, &shared, &other] {
            queue.push(p, QUEUED);
        }
        queue.push(&base, REQUESTED);
        assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &base));
        assert_eq!(queue.compiling.len(), 2);
        // Skip the shared stages while worker 0 compiles them.
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &other));
        queue.done(1);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &shared));
        assert!(queue.compiling.is_empty());

        queue.push(&quad, QUEUED);
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &quad));
        assert_eq!(queue.compiling, [(1, Arc::as_ptr(&pixel) as usize | 1)]);
        let again = Arc::new(Pending::quad_of(&base));
        queue.push(&again, REQUESTED);
        assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &again));
        assert!(queue.compiling.is_empty());
        let normal = Arc::new(Pending::new(base.shaders.clone(), None));
        queue.push(&normal, QUEUED);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &normal));
        assert!(queue.compiling.is_empty());
    }


    #[test]
    fn worker_counts_fit_the_free_ram_at_the_start() {
        // Plenty free (or not known): as by CPU and installed RAM.
        assert_eq!(fit_to_free_ram((8, 8), None), (8, 8));
        assert_eq!(fit_to_free_ram((8, 8), Some(20 * GIB)), (8, 8));
        assert_eq!(fit_to_free_ram((12, 16), Some(48 * GIB)), (12, 16));
        assert_eq!(fit_to_free_ram((8, 8), Some(12 * GIB)), (8, 8));
        // Less: one worker per 1.5 GiB free.
        assert_eq!(fit_to_free_ram((8, 8), Some(9 * GIB)), (6, 6));
        assert_eq!(fit_to_free_ram((12, 16), Some(16 * GIB)), (10, 10));
        assert_eq!(fit_to_free_ram((8, 8), Some(6 * GIB - 1)), (3, 3));
        // Never under two, nor over what was given.
        assert_eq!(fit_to_free_ram((8, 8), Some(GIB)), (2, 2));
        assert_eq!(fit_to_free_ram((8, 8), Some(0)), (2, 2));
        assert_eq!(fit_to_free_ram((2, 4), Some(0)), (2, 2));
        assert_eq!(fit_to_free_ram((1, 1), Some(0)), (1, 1));
        // The burst count is never under the steady one.
        for avail in [0, GIB, 4 * GIB, 9 * GIB, 64 * GIB] {
            let (steady, held) = fit_to_free_ram((12, 16), Some(avail));
            assert!(held >= steady, "{avail}");
        }
    }

    #[test]
    fn bulk_limits_recover_in_stages_without_parking_the_last_worker() {
        let mut limit = BulkLimit::Full;
        for (bytes, count) in [
            (COMMIT_LOW_BYTES, 8),
            (COMMIT_LOW_BYTES - 1, 2),
            (CRITICAL_BYTES - 1, 1),
            (COMMIT_LOW_BYTES - 1, 1),
            (COMMIT_LOW_BYTES, 2),
            (RESUME_BYTES - 1, 2),
            (RESUME_BYTES, 8),
        ] {
            limit = limit.update(Some(bytes));
            assert_eq!(limit.slots(8), count);
        }
        assert_eq!(BulkLimit::Critical.update(None), BulkLimit::Full);
    }

    #[test]
    fn bulk_workers_recheck_headroom_before_claiming_the_only_job() {
        for (commit, phys) in [(8 * GIB, 842 << 20), (296 << 20, 8 * GIB)] {
            let mut queue = Queue::new();
            let p = Arc::new(Pending::new(Vec::new(), None));
            assert!(!queue.pause_for_memory(2, || panic!("empty queue")));
            assert_eq!(queue.push(&p, QUEUED), Some(true));
            assert!(queue.pause_for_memory(1, || Some((commit, phys))));
            assert_eq!(p.queue_state.load(Ordering::Relaxed), QUEUED);
            assert!(queue.pause_for_memory(2, || Some((8 * GIB, COMMIT_LOW_BYTES))));
            assert!(!queue.pause_for_memory(0, || panic!("last worker cannot pause")));
            assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
        }
    }

    #[test]
    fn worker_counts_scale_with_cpu_and_ram() {
        // 16 GB PCs cap at 4 workers even on high-core CPUs.
        assert_eq!(default_workers_for(16, Some(15)), 4);
        assert_eq!(hold_workers_for(16, Some(15)), 4);
        // 32 GB, 12-thread PC: capped at 8 workers (both steady and hold) to avoid RAM exhaustion (#239).
        assert_eq!(default_workers_for(12, Some(31)), 8);
        assert_eq!(hold_workers_for(12, Some(31)), 8);
        // 64 GB, 16-thread PC: 12 steady, 16 during startup menu hold.
        assert_eq!(default_workers_for(16, Some(63)), 12);
        assert_eq!(hold_workers_for(16, Some(63)), 16);
        // 128 GB, 32-thread PC: 24 steady and 24 hold.
        assert_eq!(default_workers_for(32, Some(127)), 24);
        assert_eq!(hold_workers_for(32, Some(127)), 24);
        // Burst workers only exit once menu hold ends.
        assert!(!leaves(15, 12, true));
        assert!(leaves(15, 12, false));
        assert!(!leaves(11, 12, false));
    }

    #[test]
    fn drawn_samples_do_not_allow_unseen_preloads_below_their_floor() {
        for headroom in [(3 * GIB, 8 * GIB), (8 * GIB, 3 * GIB)] {
            let checks = PreloadChecks::new();
            let allow = |tier| {
                let floor = preload_floor_for(PreloadNoDepthMode::Auto, tier).unwrap();
                checks.allows(tier, floor, || Some(headroom))
            };
            // With one shared counter only the drawn requests would sample.
            for _ in 0..2 {
                assert!(allow(TIER_DRAWN));
                for _ in 0..31 {
                    assert!(!allow(TIER_NO_DEPTH_SHADOW));
                }
            }
        }
    }

    #[test]
    fn preload_samples_are_shared_by_unseen_tiers_and_expire_after_32_admissions() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
        assert!(checks.allows(TIER_NO_DEPTH_SHADOW, floor, || Some((floor, floor))));
        for _ in 1..32 {
            assert!(checks.allows(TIER_NO_DEPTH_OTHER, floor, || panic!("sampled too early")));
        }
        assert!(!checks.allows(TIER_NO_DEPTH_OTHER, floor, || Some((floor, floor - 1))));
        assert!(!checks.allows(TIER_NO_DEPTH_SHADOW, floor, || panic!("group already stopped")));
        assert!(checks.allows(TIER_DRAWN, PRELOAD_DRAWN_FLOOR_BYTES, || None));
    }

    #[test]
    fn late_preload_sample_cannot_restart_a_stopped_group() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        // A second worker finishes its check while the first is still sampling.
        assert!(!checks.allows(TIER_DRAWN, floor, || {
            assert!(!checks.allows(TIER_DRAWN, floor, || Some((0, 0))));
            Some((8 * GIB, 8 * GIB))
        }));
        assert!(!checks.allows(TIER_DRAWN, floor, || panic!("group already stopped")));
    }

    #[test]
    fn delayed_sample_is_retried_after_another_full_interval() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let first = std::cell::Cell::new(true);
        assert!(!checks.allows(TIER_DRAWN, floor, || {
            if first.replace(false) {
                // Other workers fill one interval before this sample returns.
                for _ in 0..32 {
                    assert!(checks.allows(TIER_DRAWN, floor, || Some((floor, floor))));
                }
                Some((floor, floor))
            } else {
                Some((floor - 1, floor))
            }
        }));
    }

    #[test]
    fn preload_no_depth_mode_parsing_and_ram_floors() {
        assert_eq!(parse_preload_no_depth_mode(None, false), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode(None, true), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode(Some("all"), true), PreloadNoDepthMode::All);
        assert_eq!(parse_preload_no_depth_mode(Some("force"), false), PreloadNoDepthMode::Force);
        assert_eq!(parse_preload_no_depth_mode(Some("shadows"), false), PreloadNoDepthMode::Auto);
        assert_eq!(parse_preload_no_depth_mode(Some("drawn"), false), PreloadNoDepthMode::Drawn);
        assert_eq!(parse_preload_no_depth_mode(Some("0"), false), PreloadNoDepthMode::Off);
        assert_eq!(parse_preload_no_depth_mode(Some("off"), false), PreloadNoDepthMode::Off);

        // Auto preloads drawn and rts=0 shadow casters, skipping unseen non-shadow and graphics_depth.
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NONE), None);
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Auto, TIER_DRAWN),
            Some(PRELOAD_DRAWN_FLOOR_BYTES)
        );
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW),
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        );
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_OTHER), None);

        // All includes TIER_NO_DEPTH_OTHER at 4 GiB floor; Force lowers floor to 1.5 GiB.
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::All, TIER_NO_DEPTH_OTHER),
            Some(PRELOAD_UNSEEN_FLOOR_BYTES)
        );
        assert_eq!(
            preload_floor_for(PreloadNoDepthMode::Force, TIER_NO_DEPTH_OTHER),
            Some(PRELOAD_ALL_FLOOR_BYTES)
        );

        // Drawn skips both unseen tiers; Off skips all.
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_NO_DEPTH_SHADOW), None);
        assert!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_DRAWN).is_some());
        assert_eq!(preload_floor_for(PreloadNoDepthMode::Off, TIER_DRAWN), None);

        // RAM headroom check enforces both commit and physical free RAM floors.
        assert!(headroom_allows_preload(Some((8 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(!headroom_allows_preload(Some((3 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(!headroom_allows_preload(Some((8 * GIB, 3 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
        assert!(headroom_allows_preload(None, PRELOAD_UNSEEN_FLOOR_BYTES));
    }

    #[test]
    fn paused_preload_group_recovers_after_headroom_rises_above_resume_band() {
        let checks = PreloadChecks::new();
        let floor = PRELOAD_DRAWN_FLOOR_BYTES;
        let resume = floor + (512 << 20);
        // Dip below floor pauses the group.
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((4 * GIB, floor - 1))));
        // Next 63 calls stay paused without sampling.
        for _ in 1..64 {
            assert!(!checks.allows(TIER_DRAWN, floor, || panic!("re-sampled during pause cooldown")));
        }
        // On the 64th call, headroom above floor but below resume band stays paused.
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((4 * GIB, resume - 1))));
        for _ in 1..64 {
            assert!(!checks.allows(TIER_DRAWN, floor, || panic!("re-sampled too early after stayed-paused")));
        }
        // Once headroom rises to the resume band, preloading resumes.
        assert!(checks.allows(TIER_DRAWN, floor, || Some((resume, resume))));
        assert!(checks.allows(TIER_DRAWN, floor, || panic!("should admit within resumed stride")));
    }
}
