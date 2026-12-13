//! NVIDIA DLSS or AMD FSR in place of the title's FidelityFX upscaler
//! (on by default; `LARP_UPSCALER=off` leaves the title as it is).
//!
//! The title calls FidelityFX through four imports of
//! `amd_fidelityfx_loader_xbox.dll`; `apps/larp` puts [`create_context`],
//! [`destroy_context`], [`query`] and [`dispatch`] in their slots, so the
//! console's FidelityFX code never runs. The descriptions are FidelityFX's
//! public API (`ffx_api.h`, `ffx_upscale.h`): a context is an object of
//! ours, made for DLSS or for FSR ([`crate::fsr`]) as the upscaler taken
//! when the title makes it. On a DLSS context the jitter queries are
//! answered as FSR answers them, and a dispatch is a DLSS evaluation
//! recorded into the title's host list where the dispatch stands; on an
//! FSR context both are AMD's runtime's. The title picks the FidelityFX path
//! only on a Series S; `apps/larp` detours its pick, after [`prepare`]
//! or [`crate::fsr::prepare`] said one of the two is ready.
//!
//! Which upscaler answers (the title's own, DLSS or FSR), and at what part
//! of the output size the title renders for DLSS or FSR, is asked for at any
//! time ([`ask_upscaler`], [`ask_scale`]: the layer's settings) and taken up
//! where the title takes up its own
//! settings: at its start and at its frame reset, which makes the
//! render-size targets, the upscaler and its context again from sizes it
//! asks for anew: every reset
//! destroys the title's FidelityFX context and makes it again (its callback
//! 18, "FidelityFX upscaler (FSR)"), so a change between DLSS and FSR is
//! a context of the other kind. The reset's
//! callback that sets those sizes is detoured ([`resetting`]) and what is
//! asked is taken there, so every size the reset reads is the new one and
//! none read before it is; outside a reset the title is answered as it was
//! at the last. A change asks the title for the reset by the request its
//! own settings raise, on the title's render thread as it begins a frame
//! ([`render_frame_begins`]). The thread matters: the render thread tests
//! the request twice at a frame's end, before and after it lets the update
//! thread go on. A reset found at the first test runs while the update
//! thread waits; one found only at the second runs while the update thread
//! builds the next frame, which is then recorded with pointers the reset
//! freed (the cascade shadows' shader instance, for one). Raised on the
//! render thread at its frame's begin, the request is there at the first test.
//!
//! NGX is called by function pointer from the driver's core library
//! (`_nvngx.dll`), not linked: nothing of NVIDIA's is part of this program.
//! Its parameter maps are a C++ interface, called through its table of
//! virtual functions, whose layout is checked at start ([`Layout`]).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use crate::console::Console;
use crate::object::This;

mod bias_mask;
pub mod nr;

/// The title's upscaler is answered by DLSS or FSR where the host has one
/// (checked when the title loads; with neither, the title keeps its own).
/// `LARP_UPSCALER=off` leaves the title's own, unhooked.
pub fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_UPSCALER").map_or(true, |v| !v.trim().eq_ignore_ascii_case("off")))
}

/// The upscalers: the title's own (TAA2), DLSS, FSR, XeSS.
pub const OWN: u32 = 0;
pub const DLSS: u32 = 1;
pub const FSR: u32 = 2;
pub const XESS: u32 = 3;
/// Asked for: the default ([`ask_upscaler`]).
const DEFAULT: u32 = u32::MAX;

/// What is asked for: the upscaler, and the render size as a part of the
/// output size (an `f32`'s bits).
static ASKED_UPSCALER: AtomicU32 = AtomicU32::new(DEFAULT);
static ASKED_SCALE: AtomicU32 = AtomicU32::new(0x3F00_0000);

/// What the title is answered with: the scale's bits, the upscaler above
/// them ([`UPSCALER_SHIFT`]); nothing until the title first asks.
static TAKEN: AtomicU64 = AtomicU64::new(NOT_TAKEN);
const NOT_TAKEN: u64 = u64::MAX;
const UPSCALER_SHIFT: u32 = 32;

/// Why DLSS, FSR and XeSS, by their number less one, cannot answer in this run.
static MISSING: [OnceLock<String>; 3] = [const { OnceLock::new() }; 3];

/// The title's request for its frame reset (`g_frame_reset_request`, a
/// byte), as an address; 0 where the reset is not hooked, and what is asked
/// later than the start is then for the next start.
static RESET_REQUEST: AtomicUsize = AtomicUsize::new(0);

/// The title's render thread tells its frames' begins
/// ([`render_frame_begins`]); without them the request is not raised.
static RENDER_THREAD: AtomicBool = AtomicBool::new(false);

/// Why neither DLSS nor FSR answers in this run, where neither can.
static NOT_USED: OnceLock<String> = OnceLock::new();

/// Tile edge used by the title's spatial filters and sixteenth-size targets.
const GRID: i32 = 16;

/// Whether `upscaler` can answer in this run.
fn ready(upscaler: u32) -> bool {
    match upscaler {
        DLSS => NGX.get().is_some(),
        FSR => crate::fsr::ready(),
        XESS => crate::xess::ready(),
        _ => true,
    }
}

fn name(upscaler: u32) -> &'static str {
    match upscaler {
        DLSS => "DLSS",
        FSR => "FSR",
        XESS => "XeSS",
        _ => "the title's own",
    }
}

/// The upscaler of what is asked or taken.
fn upscaler_of(taken: u64) -> u32 {
    (taken >> UPSCALER_SHIFT) as u32
}

/// The upscaler asked for, as it can answer: the default is DLSS where it
/// is ready, else FSR where it is, else the title's own; one asked that is
/// not ready leaves the title's own ([`status`] says why).
fn asked_upscaler() -> u32 {
    match ASKED_UPSCALER.load(Relaxed) {
        DEFAULT => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(OWN),
        u if ready(u) => u,
        _ => OWN,
    }
}

/// The settled output, only after the host has enlarged the write-combined
/// heap and alias pool and checked the back-buffer budget for this size.
/// Missing hooks, a partial patch or an unknown build leave this unset.
static BUDGETED_OUTPUT: OnceLock<(u32, u32)> = OnceLock::new();

/// Called once by the host's first settings apply after all budget patches succeed.
pub fn render_pools_ready(width: u32, height: u32) {
    if BUDGETED_OUTPUT.set((width, height)).is_ok()
        && TAKEN.load(Relaxed) == NOT_TAKEN && SIZES.load(Relaxed) == 0
        && RESET_REQUEST.load(Relaxed) != 0
        && let Some(scale) = dlss_mip_scale(selection(), None)
    {
        crate::mip_bias::set_scale(Some(scale));
    }
}

/// Series S needs the enlarged pools even when the output is a stock size.
/// Limit native mode to the output presets through 1440p.
fn native_allowed(console: Console, upscaler: u32, output: Option<(u32, u32)>) -> bool {
    console == Console::SeriesX
        || (upscaler == DLSS
            && matches!(output, Some((1280, 720 | 800) | (1664, 936) | (1680, 1050) | (1920, 1080 | 1200) | (2560, 1440))))
}

/// The same decision for F10 and the next frame reset, including Auto's
/// actual backend and the output the title settled on.
pub fn native_available() -> bool {
    let backend = if NOT_USED.get().is_some() { OWN } else { asked_upscaler() };
    native_allowed(crate::console::current(), backend, BUDGETED_OUTPUT.get().copied())
}

// Keep the previous Series S guard for custom near-native scales. Only
// exactly 1.0 opts into DLAA, including LARP_UPSCALER_SCALE overrides.
const NATIVE: f32 = 0.98;
const QUALITY: f32 = 2.0 / 3.0;

fn resolved_scale(scale: f32, console: Console, upscaler: u32, output: Option<(u32, u32)>) -> f32 {
    if console == Console::SeriesS && scale >= NATIVE && (scale != 1.0 || !native_allowed(console, upscaler, output)) {
        return QUALITY;
    }
    scale
}

fn asked_for() -> u64 {
    let upscaler = asked_upscaler();
    let scale = f32::from_bits(ASKED_SCALE.load(Relaxed));
    let scale = resolved_scale(scale, crate::console::current(), upscaler, BUDGETED_OUTPUT.get().copied());
    u64::from(scale.to_bits()) | u64::from(upscaler) << UPSCALER_SHIFT
}

fn native_fallback(taken: u64) -> bool {
    crate::console::current() == Console::SeriesS
        && upscaler_of(taken) != OWN
        && f32::from_bits(ASKED_SCALE.load(Relaxed)) >= NATIVE
        && f32::from_bits(taken as u32) == QUALITY
}

/// Asks for an upscaler: [`OWN`], [`DLSS`] or [`FSR`]; `None` (or any other
/// number) for the default. From any thread, taken at the title's frame
/// reset (module comment).
pub fn ask_upscaler(which: Option<u32>) {
    let which = which.filter(|w| matches!(*w, OWN | DLSS | FSR | XESS)).unwrap_or(DEFAULT);
    ASKED_UPSCALER.store(which, Relaxed);
}

/// `upscaler` ([`DLSS`] or [`FSR`]) cannot answer in this run: why, for
/// [`status`].
pub fn missing(upscaler: u32, why: &str) {
    if let Some(slot) = upscaler.checked_sub(1).and_then(|i| MISSING.get(i as usize)) {
        let _ = slot.set(why.to_owned());
    }
}

/// Asks for a render size of `scale` of the output size (see
/// [`render_size`]); from any thread, taken at the title's frame
/// reset.
pub fn ask_scale(scale: f64) {
    ASKED_SCALE.store((scale as f32).to_bits(), Relaxed);
}

/// The title's frame reset is hooked ([`resetting`] is called from it) and
/// its request is the byte at `request`.
pub fn reset_hooked(request: usize) {
    RESET_REQUEST.store(request, Relaxed);
    // Both upscaler hooks are installed and the title has not started.
    if let Some(scale) = dlss_mip_scale(selection(), None) {
        crate::mip_bias::set_scale(Some(scale));
    }
}

/// The begin of the render thread's frames is hooked
/// ([`render_frame_begins`] is called from it).
pub fn render_thread_hooked() {
    RENDER_THREAD.store(true, Relaxed);
}

/// Neither DLSS nor FSR can answer in this run: why, for [`status`].
pub fn not_used(why: &str) {
    let _ = NOT_USED.set(why.to_owned());
}

/// What is asked for is taken while the title runs.
pub fn live() -> bool {
    NOT_USED.get().is_none() && RESET_REQUEST.load(Relaxed) != 0 && RENDER_THREAD.load(Relaxed)
}

/// For the settings menu: how the upscaler stands against what was asked
/// for: which answers (and FSR's version), why one asked is not there, or
/// when what is asked is taken; empty with nothing to say.
pub fn status() -> String {
    if let Some(why) = NOT_USED.get() {
        return format!("Not there: {why}.");
    }
    let mut said = Vec::new();
    let asked = ASKED_UPSCALER.load(Relaxed);
    if matches!(asked, DLSS | FSR | XESS) && !ready(asked) {
        let why = MISSING[asked as usize - 1].get().map_or("not readied", String::as_str);
        said.push(format!("{} not there: {why}.", name(asked)));
    }
    match TAKEN.load(Relaxed) {
        taken if taken != NOT_TAKEN && taken != asked_for() => {
            said.push(if live() { "Waits for the title's frame reset." } else { "Taken at the next start." }.to_owned());
        }
        taken if taken != NOT_TAKEN && native_fallback(taken) => {
            said.push("Series S native mode unavailable. Using Quality.".to_owned());
        }
        taken => match upscaler_of(if taken == NOT_TAKEN { asked_for() } else { taken }) {
            DLSS => said.push("DLSS answers.".to_owned()),
            FSR => said.push(crate::fsr::version().map_or("FSR answers.".to_owned(), |v| format!("FSR {v} answers."))),
            XESS => said.push(crate::xess::version().map_or("XeSS answers.".to_owned(), |v| format!("XeSS {v} answers."))),
            _ => {}
        },
    }
    said.join(" ")
}

/// What the title is answered with: at its first question what is asked,
/// from then on what its last frame reset took ([`resetting`]).
fn taken() -> u64 {
    let asked = asked_for();
    match TAKEN.compare_exchange(NOT_TAKEN, asked, Relaxed, Relaxed) {
        Ok(_) => asked,
        Err(taken) => taken,
    }
}

/// The title's render thread begins a frame: while what is asked is not
/// what the title was answered with, its request for the frame reset is
/// raised, here and on this thread so that the frame's end finds it at its
/// first test (module comment), and at every frame until the reset has
/// taken it.
pub fn render_frame_begins() {
    let request = RESET_REQUEST.load(Relaxed);
    let taken = TAKEN.load(Relaxed);
    if request != 0 && taken != NOT_TAKEN && taken != asked_for() {
        // SAFETY: the title's global in its mapped image, a byte its own
        // code sets to 1 (`frame_reset_request`) and reads on its update
        // and render threads.
        unsafe { (request as *mut u8).write_volatile(1) };
    }
}

/// The upscaler that answers as the title was last told, or as asked
/// before it was told anything (for the settings menu): [`OWN`], [`DLSS`]
/// or [`FSR`].
pub(crate) fn upscaler() -> u32 {
    upscaler_of(selection())
}

fn selection() -> u64 {
    match TAKEN.load(Relaxed) {
        NOT_TAKEN => asked_for(),
        taken => taken,
    }
}

/// DLSS or FSR answers as the title was last told, or as asked before it
/// was told anything (for the settings menu).
pub(crate) fn on() -> bool {
    upscaler() != OWN
}

// Tequila 94e3ef8: the first samplers can precede the first dispatch.
// Use only the selected, available DLSS backend and replace the provisional
// scale as soon as the title sizes its targets (including tile rounding).
fn dlss_mip_scale(selected: u64, measured: Option<f32>) -> Option<f32> {
    (upscaler_of(selected) == DLSS)
        .then(|| measured.unwrap_or_else(|| f32::from_bits(selected as u32)))
        .filter(|ratio| ratio.is_finite() && *ratio > 0.0)
}

/// The title's frame reset is about to set its output and render size, the
/// first thing it makes again: what is asked is taken from here on.
pub fn resetting() {
    SIZES.store(0, Relaxed);
    crate::slotfree::frame_reset();
    crate::rr::reset_guides(None);
    let asked = asked_for();
    let active = wanted() && NOT_USED.get().is_none() && upscaler_of(asked) != OWN;
    crate::mip_bias::set_scale(active.then(|| f32::from_bits(asked as u32)));
    let was = TAKEN.swap(asked, Relaxed);
    if was != asked {
        tracing::info!(
            upscaler = name(upscaler_of(asked)),
            scale = f32::from_bits(asked as u32),
            "upscaler: the settings' choice taken at the title's frame reset"
        );
    }
}

/// DLSS or FSR answers in place of the title's own upscaler (for the
/// detour of its pick): the layer answers the title's FidelityFX path.
pub fn answers() -> bool {
    upscaler_of(taken()) != OWN
}

/// Ask the title for the active image size before it builds its render targets.
/// NGX receives the actual dispatch rectangle, independent of context capacity.
pub fn render_size(width: i32, height: i32) -> (i32, i32) {
    let selected = taken();
    let mut scale = f32::from_bits(selected as u32);
    // Check the hook arguments too: a changed or substituted output must
    // never inherit a different size's permission to render natively.
    let mismatch = scale == 1.0
        && crate::console::current() == Console::SeriesS
        && BUDGETED_OUTPUT.get().copied() != Some((width as u32, height as u32));
    if mismatch {
        scale = QUALITY;
    }
    if mismatch || native_fallback(selected) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                width, height, upscaler = name(upscaler_of(selected)),
                "Series S native mode unavailable. Using Quality. DLAA requires DLSS, scale 1.0 \
                 and verified render pools at a supported output up to 2560x1440."
            );
        }
    }
    let render = scaled_size(width, height, scale, upscaler_of(selected));
    // The size hook can be installed even if the mode hook failed.
    if width > 0 && render.0 > 0 && NOT_USED.get().is_none()
        && let Some(scale) = dlss_mip_scale(selected, Some(render.0 as f32 / width as f32))
    {
        crate::mip_bias::set_scale(Some(scale));
    }
    render
}

fn scaled_size(width: i32, height: i32, scale: f32, backend: u32) -> (i32, i32) {
    // Scaled render targets must agree with the number of full 16x16 tiles.
    // For example, 3440x1440 Balanced rounded to 1995x835 in 0.6.2 (#807).
    // Native DLAA uses the output rectangle itself, including 1080-line modes.
    let unit = if backend == DLSS && scale == 1.0 { 1 } else { GRID };
    let side = |output: i32| {
        let lines = (f64::from(output) * f64::from(scale) / f64::from(unit)).round() as i32;
        lines.min(output / unit).max(1) * unit
    };
    (side(width), side(height))
}

// FidelityFX API constants (`ffx_api.h`, `ffx_upscale.h`).
const FFX_OK: u32 = 0;
const FFX_ERROR: u32 = 1;
const FFX_UNKNOWN_DESCTYPE: u32 = 2;
const FFX_PARAMETER: u32 = 6;
const CREATE_UPSCALE: u64 = 0x0001_0000;
const DISPATCH_UPSCALE: u64 = 0x0001_0001;
const QUERY_PHASE_COUNT: u64 = 0x0001_0004;
const QUERY_JITTER_OFFSET: u64 = 0x0001_0005;
const QUERY_GPU_MEMORY: u64 = 0x0001_0008;
/// `FFX_UPSCALE_ENABLE_*` create flags.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MV: u32 = 1 << 1;
const FFX_MV_JITTERED: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_AUTO_EXPOSURE: u32 = 1 << 5;

// NGX constants (`nvsdk_ngx_defs.h`).
const NGX_VERSION_API: u32 = 0x15;
const NGX_ENGINE_CUSTOM: i32 = 0;
const NGX_FEATURE_SUPER_SAMPLING: i32 = 1;
const NGX_FEATURE_SUPER_SAMPLING_DENOISING: i32 = 13;
const DLSS_IS_HDR: i32 = 1 << 0;
const DLSS_MV_LOW_RES: i32 = 1 << 1;
const DLSS_MV_JITTERED: i32 = 1 << 2;
const DLSS_DEPTH_INVERTED: i32 = 1 << 3;
const DLSS_AUTO_EXPOSURE: i32 = 1 << 6;
/// `NVSDK_NGX_DLSS_Hint_Render_Preset_K`: the transformer model's default
/// for DLAA, Quality and Balanced.
const PRESET_K: u32 = 11;

/// `NVSDK_NGX_SUCCEED`.
pub(crate) fn succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != 0xBAD0_0000
}

// The core's exports (`nvsdk_ngx.h`; `__cdecl`, the Win64 convention).
type InitProjectId = unsafe extern "C" fn(
    project: *const u8,
    engine: i32,
    engine_version: *const u8,
    data_path: *const u16,
    device: *mut c_void,
    version: u32,
    info: *const CommonInfo,
) -> u32;
pub(crate) type GetParams = unsafe extern "C" fn(out: *mut *mut Params) -> u32;
pub(crate) type DestroyParams = unsafe extern "C" fn(params: *mut Params) -> u32;
pub(crate) type CreateFeature =
    unsafe extern "C" fn(list: *mut c_void, feature: i32, params: *mut Params, handle: *mut *mut c_void) -> u32;
pub(crate) type EvaluateFeature =
    unsafe extern "C" fn(list: *mut c_void, handle: *const c_void, params: *const Params, progress: *const c_void) -> u32;
pub(crate) type ReleaseFeature = unsafe extern "C" fn(handle: *mut c_void) -> u32;
type LogCallback = unsafe extern "C" fn(message: *const u8, level: u32, feature: i32);

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
struct CommonInfo {
    paths: *const *const u16,
    path_count: u32,
    internal: *mut c_void,
    log: Option<LogCallback>,
    log_level: u32,
    other_sinks_off: bool,
}

/// `NVSDK_NGX_Parameter`: a C++ object, its virtual function table first.
#[repr(C)]
pub(crate) struct Params {
    vtable: *const usize,
}

/// Where each `Set` and `Get` overload of `NVSDK_NGX_Parameter` is in its
/// table. Declared: `Set` for u64, f32, f64, u32, i32, D3D11, D3D12,
/// pointer, the same eight `Get`, then `Reset`. MSVC places the overloads
/// of one name in reverse order of declaration; which layout the core has
/// is found at start ([`probe`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    set_u32: usize,
    set_i32: usize,
    set_f32: usize,
    set_d3d12: usize,
    set_pointer: usize,
    get_u32: usize,
    get_i32: usize,
    get_f32: usize,
    name: &'static str,
}

const LAYOUTS: [Layout; 2] = [
    Layout {
        set_u32: 4,
        set_i32: 3,
        set_f32: 6,
        set_d3d12: 1,
        set_pointer: 0,
        get_u32: 12,
        get_i32: 11,
        get_f32: 14,
        name: "overloads in reverse order",
    },
    Layout {
        set_u32: 3,
        set_i32: 4,
        set_f32: 1,
        set_d3d12: 6,
        set_pointer: 7,
        get_u32: 11,
        get_i32: 12,
        get_f32: 9,
        name: "overloads in declared order",
    },
];

/// A parameter map of NGX's and the layout of its table.
#[derive(Clone, Copy)]
pub(crate) struct Map {
    pub(crate) params: *mut Params,
    pub(crate) layout: Layout,
}

impl Map {
    fn slot(&self, index: usize) -> usize {
        // SAFETY: a live map from the core; its table has 17 entries and
        // every index here is below that.
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(crate) fn set_u32(&self, name: &std::ffi::CStr, value: u32) {
        // SAFETY: the table's entry for this overload ([`Layout`]).
        let f: unsafe extern "C" fn(*mut Params, *const u8, u32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_u32)) };
        // SAFETY: a live map and a terminated name.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_i32(&self, name: &std::ffi::CStr, value: i32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, i32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_i32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_f32(&self, name: &std::ffi::CStr, value: f32) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, f32) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_f32)) };
        // SAFETY: as `set_u32`.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_resource(&self, name: &std::ffi::CStr, value: *mut c_void) {
        // SAFETY: as `set_u32`.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *mut c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_d3d12)) };
        // SAFETY: as `set_u32`; NGX holds no reference to the resource.
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    pub(crate) fn set_pointer(&self, name: &std::ffi::CStr, value: *const c_void) {
        // SAFETY: this is the void-pointer setter, with a live map and a terminated name.
        let f: unsafe extern "C" fn(*mut Params, *const u8, *const c_void) =
            unsafe { std::mem::transmute(self.slot(self.layout.set_pointer)) };
        unsafe { f(self.params, name.as_ptr().cast(), value) };
    }

    /// A `Get` overload into eight bytes (wider than any of the kinds read).
    fn get(&self, index: usize, name: &std::ffi::CStr) -> Option<u64> {
        let mut out = 0u64;
        // SAFETY: the table's entry; every overload takes a pointer to at
        // most eight bytes.
        let f: unsafe extern "C" fn(*const Params, *const u8, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(index)) };
        // SAFETY: a live map, a terminated name and eight writable bytes.
        let result = unsafe { f(self.params, name.as_ptr().cast(), &mut out) };
        succeeded(result).then_some(out)
    }

    pub(crate) fn get_i32(&self, name: &std::ffi::CStr) -> Option<i32> {
        self.get(self.layout.get_i32, name).map(|v| v as u32 as i32)
    }

    pub(crate) fn get_u32(&self, name: &std::ffi::CStr) -> Option<u32> {
        self.get(self.layout.get_u32, name).map(|v| v as u32)
    }
}

/// The core's functions and what init gave.
pub(crate) struct Ngx {
    pub(crate) allocate: GetParams,
    /// `NVSDK_NGX_D3D12_GetCapabilityParameters`: a map of the caller's own
    /// with the core's capabilities in it ([`crate::dlss::nr`] makes its
    /// feature with one).
    pub(crate) capability: GetParams,
    /// Keep the model directory distinct from the other NGX search paths.
    model_dir: Option<String>,
    extra_dirs: Vec<String>,
    pub(crate) destroy: DestroyParams,
    pub(crate) create: CreateFeature,
    pub(crate) evaluate: EvaluateFeature,
    pub(crate) release: ReleaseFeature,
    pub(crate) layout: Layout,
    preset: u32,
    negate_jitter: bool,
    rr_available: bool,
}

// SAFETY: function pointers into the core, and plain values.
unsafe impl Send for Ngx {}
// SAFETY: as above; calls into NGX go under [`LOCK`].
unsafe impl Sync for Ngx {}

static NGX: OnceLock<Ngx> = OnceLock::new();

/// The core, once [`prepare`] made it ready.
pub(crate) fn ngx() -> Option<&'static Ngx> {
    NGX.get()
}

pub fn rr_available() -> bool {
    NGX.get().is_some_and(|ngx| ngx.rr_available)
}

/// Whether startup would use DLSS with the RR runtime available.
pub fn rr_at_start() -> bool {
    rr_available() && asked_upscaler() == DLSS
}

/// NGX's calls are not thread-safe: every one goes under this.
static LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn lock() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// A UTF-16 string, terminated.
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

/// The folders the registry names for NGX's core, in the order NVIDIA's
/// own loader reads them (`nvsdk_ngx_loader.h`): the driver's keys (a
/// driver installed into the driver store), then the older location, which
/// is the one Wine and Proton set. The loader's first source, a query of
/// the adapter for the same path, is not made.
fn core_folders() -> Vec<String> {
    [
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\Parameters\NGXCore", "NGXPath"),
        (r"SYSTEM\CurrentControlSet\Services\nvlddmkm\NGXCore", "NGXPath"),
        (r"SOFTWARE\NVIDIA Corporation\Global\NGXCore", "FullPath"),
    ]
    .into_iter()
    .filter_map(|(key, value)| registry_text(key, value))
    .collect()
}

/// A text value under `HKEY_LOCAL_MACHINE`.
pub(super) fn registry_text(key: &str, value: &str) -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide(key);
    let value = wide(value);
    let mut buffer = vec![0u16; 1024];
    let mut bytes = (buffer.len() * 2) as u32;
    // SAFETY: terminated strings and a buffer of `bytes` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut bytes,
        )
    };
    if status != 0 {
        return None;
    }
    let len = buffer.iter().position(|&c| c == 0).unwrap_or(buffer.len());
    Some(String::from_utf16_lossy(&buffer[..len]))
}

/// Loads NGX's core: from the registry's folders, else by name.
fn load_core() -> Result<(usize, String), String> {
    use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
    let mut tried = Vec::new();
    let named = core_folders().into_iter().map(|folder| format!(r"{}\_nvngx.dll", folder.trim_end_matches('\\')));
    for path in named.chain(["_nvngx.dll".to_owned(), "nvngx.dll".to_owned()]) {
        let w = wide(&path);
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(w.as_ptr()) };
        if !module.is_null() {
            return Ok((module as usize, path));
        }
        tried.push(path);
    }
    Err(format!("no NGX core ({})", tried.join(", ")))
}

fn export(module: usize, name: &std::ffi::CStr) -> Result<usize, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: a loaded module and a terminated name.
    match unsafe { GetProcAddress(module as _, name.as_ptr().cast()) } {
        Some(f) => Ok(f as usize),
        None => Err(format!("the NGX core has no {}", name.to_string_lossy())),
    }
}

/// NGX's own log lines (`LARP_DLSS_LOG=1`).
unsafe extern "C" fn ngx_log(message: *const u8, _level: u32, _feature: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NGX passes a terminated string, valid for the call.
    let text = unsafe { std::ffi::CStr::from_ptr(message.cast()) };
    tracing::debug!("NGX: the library says: {}", text.to_string_lossy().trim_end());
}

/// Which layout the core's parameter maps have: an integer and a float set
/// and read back on a map of its own. None if neither layout reads them.
fn probe(allocate: GetParams, destroy: DestroyParams) -> Option<Layout> {
    for layout in LAYOUTS {
        let mut params = std::ptr::null_mut();
        // SAFETY: the core's export; it writes the map's pointer.
        if !succeeded(unsafe { allocate(&mut params) }) || params.is_null() {
            return None;
        }
        let map = Map { params, layout };
        map.set_u32(c"larp.probe.u32", 0x1234_5678);
        map.set_f32(c"larp.probe.f32", 2.5);
        let whole = map.get_u32(c"larp.probe.u32") == Some(0x1234_5678)
            && map.get(layout.get_f32, c"larp.probe.f32").map(|v| v as u32) == Some(2.5f32.to_bits());
        // SAFETY: a map from `allocate`.
        unsafe { destroy(params) };
        if whole {
            return Some(layout);
        }
    }
    None
}

/// The preset asked (`LARP_DLSS_PRESET`: a letter or the number), else K.
fn preset() -> u32 {
    match std::env::var("LARP_DLSS_PRESET") {
        Ok(v) => {
            let v = v.trim();
            match v.parse::<u32>() {
                Ok(n) => n,
                Err(_) => match v.to_ascii_uppercase().as_bytes() {
                    [c @ b'A'..=b'O'] => u32::from(c - b'A') + 1,
                    _ => PRESET_K,
                },
            }
        }
        Err(_) => PRESET_K,
    }
}

fn preset_name(preset: u32) -> String {
    match preset {
        1..=15 => char::from(b'A' + (preset - 1) as u8).to_string(),
        n => n.to_string(),
    }
}

/// NGX searches the executable and the optional model directory. An
/// already-loaded runtime can also come from the driver or an interposer.
fn rr_runtime_present(model: Option<&str>) -> bool {
    const DLL: &str = "nvngx_dlssd.dll";
    let name = wide(DLL);
    // SAFETY: the module name is terminated; this lookup leaves NGX in charge of loading it.
    let loaded = unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(name.as_ptr()) };
    !loaded.is_null()
        || model.is_some_and(|dir| std::path::Path::new(dir).join(DLL).is_file())
        || std::env::current_exe().ok().is_some_and(|exe| exe.with_file_name(DLL).is_file())
        || std::path::Path::new(DLL).is_file()
}

/// Makes NGX ready on the host device, before the title runs: loads the
/// core, initialises it with a project identifier, asks whether DLSS is
/// there and checks the parameter maps' layout. Ok: the line to print;
/// Err: why DLSS is not used.
pub fn prepare() -> Result<String, String> {
    let _zone = larp_tracy::zone!("upscaler: prepare");
    let host = crate::host::host().ok_or("no host D3D12 device")?;
    if !larp_shader::emit::host_nvidia() {
        return Err("DLSS requires an NVIDIA adapter".to_owned());
    }
    let (module, core) = load_core()?;
    let init = export(module, c"NVSDK_NGX_D3D12_Init_ProjectID")?;
    let get_capability = export(module, c"NVSDK_NGX_D3D12_GetCapabilityParameters")?;
    let allocate = export(module, c"NVSDK_NGX_D3D12_AllocateParameters")?;
    let destroy = export(module, c"NVSDK_NGX_D3D12_DestroyParameters")?;
    let create = export(module, c"NVSDK_NGX_D3D12_CreateFeature")?;
    let evaluate = export(module, c"NVSDK_NGX_D3D12_EvaluateFeature")?;
    let release = export(module, c"NVSDK_NGX_D3D12_ReleaseFeature")?;
    // SAFETY: the core's exports, of these signatures (`nvsdk_ngx.h`).
    let (init, get_capability, allocate, destroy, create, evaluate, release): (
        InitProjectId,
        GetParams,
        GetParams,
        DestroyParams,
        CreateFeature,
        EvaluateFeature,
        ReleaseFeature,
    ) = unsafe {
        (
            std::mem::transmute::<usize, InitProjectId>(init),
            std::mem::transmute::<usize, GetParams>(get_capability),
            std::mem::transmute::<usize, GetParams>(allocate),
            std::mem::transmute::<usize, DestroyParams>(destroy),
            std::mem::transmute::<usize, CreateFeature>(create),
            std::mem::transmute::<usize, EvaluateFeature>(evaluate),
            std::mem::transmute::<usize, ReleaseFeature>(release),
        )
    };
    // The model's folder (plus any Reflex 2 latewarp folder), searched after the program's own.
    let model = std::env::var("LARP_DLSS_PATH").ok().filter(|p| !p.trim().is_empty());
    let mut extra_dirs: Vec<String> = Vec::new();
    for extra in [
        std::env::var("LARP_LATEWARP_PATH").ok(),
        std::env::var("LARP_STREAMLINE_DIR").ok(),
        crate::framewarp::latewarp_search_dir(),
    ]
    .into_iter()
    .flatten()
    {
        let t = extra.trim();
        if !t.is_empty() && !model.iter().chain(&extra_dirs).any(|d| d.eq_ignore_ascii_case(t)) {
            extra_dirs.push(t.to_owned());
        }
    }
    // Kept for the run: NGX may look in these folders after init returns.
    let paths: &'static [*const u16] = Box::leak(
        model
            .iter()
            .chain(&extra_dirs)
            .map(|p| Box::leak(wide(p).into_boxed_slice()).as_ptr())
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    );
    let log = std::env::var_os("LARP_DLSS_LOG").is_some_and(|v| v == "1");
    let info: &'static CommonInfo = Box::leak(Box::new(CommonInfo {
        paths: if paths.is_empty() { std::ptr::null() } else { paths.as_ptr() },
        path_count: paths.len() as u32,
        internal: std::ptr::null_mut(),
        log: log.then_some(ngx_log as LogCallback),
        log_level: u32::from(log),
        other_sinks_off: false,
    }));
    // NGX writes its own files (logs) under this folder.
    let data = wide(&std::env::temp_dir().to_string_lossy());
    // A project identifier of ours (GUID form), engine "custom".
    const PROJECT: &std::ffi::CStr = c"6e0c1f52-5b0a-4c1e-9d63-2f1a7c9b4d10";
    // SAFETY: the export, with terminated strings, the live host device and
    // an information block that outlives the call.
    let result = unsafe {
        init(
            PROJECT.as_ptr().cast(),
            NGX_ENGINE_CUSTOM,
            c"1.0".as_ptr().cast(),
            data.as_ptr(),
            host.device.as_raw(),
            NGX_VERSION_API,
            info,
        )
    };
    if !succeeded(result) {
        return Err(format!("NGX init refused ({result:#x}; core {core})"));
    }
    let held = lock();
    let layout = probe(allocate, destroy).ok_or("NGX's parameter maps have neither known layout")?;
    let mut caps = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { get_capability(&mut caps) };
    if !succeeded(result) || caps.is_null() {
        return Err(format!("NGX gave no capability parameters ({result:#x})"));
    }
    let map = Map { params: caps, layout };
    let available = map.get_i32(c"SuperSampling.Available");
    let old_driver = map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
    let init_result = map.get_i32(c"SuperSampling.FeatureInitResult");
    let rr_capable = map.get_i32(c"SuperSamplingDenoising.Available") == Some(1);
    let rr_available = rr_capable && rr_runtime_present(model.as_deref());
    // SAFETY: a map from `get_capability`, which the caller destroys.
    unsafe { destroy(caps) };
    drop(held);
    if old_driver.is_some_and(|v| v != 0) {
        return Err("DLSS needs a newer driver".to_owned());
    }
    if available != Some(1) {
        return Err(format!(
            "DLSS is not available (SuperSampling.Available {available:?}, FeatureInitResult {init_result:?}; \
             model folder {})",
            model.as_deref().unwrap_or("none: LARP_DLSS_PATH unset")
        ));
    }
    let preset = preset();
    let negate_jitter = std::env::var("LARP_DLSS_JITTER").as_deref() == Ok("negate");
    let _ = NGX.set(Ngx {
        allocate,
        capability: get_capability,
        model_dir: model.clone(),
        extra_dirs,
        destroy,
        create,
        evaluate,
        release,
        layout,
        preset,
        negate_jitter,
        rr_available,
    });
    Ok(format!(
        "NGX core {core}, model folder {}, preset {}, RR {}, parameter maps with {}{}",
        model.as_deref().unwrap_or("none (the program's own)"),
        preset_name(preset),
        if rr_available { "available" } else { "unavailable" },
        layout.name,
        if negate_jitter { ", jitter negated (LARP_DLSS_JITTER=negate)" } else { "" }
    ))
}

/// The title's mode pick went through the detour: `picked` is what the
/// title's function gave, `answered` what the title is told.
pub fn mode_picked(picked: u32, answered: u32) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if picked != answered && !SAID.swap(true, Relaxed) {
        tracing::debug!(picked, answered, "upscaler: the title's mode pick answered with FidelityFX in place of its own, run by DLSS or FSR");
    }
    FORCED.fetch_add(u64::from(picked != answered), Relaxed);
}

/// A DLSS feature and the parameter map it is evaluated with. Released
/// when the last share goes: the context's, and each host list's that
/// evaluated it ([`crate::host::HostList::hold`]), let go once it has run.
struct Feature {
    handle: usize,
    params: usize,
    /// Render and output size it was made for.
    render: [u32; 2],
    output: [u32; 2],
    quality: i32,
    /// Made to find the exposure itself (the context's flag, or a dispatch
    /// without an exposure texture).
    auto_exposure: bool,
    /// None for Super Resolution, or whether RR packs roughness with normals.
    packed: Option<bool>,
    last_evaluated: AtomicU64,
}

impl Drop for Feature {
    fn drop(&mut self) {
        let Some(ngx) = NGX.get() else { return };
        let _held = lock();
        // SAFETY: a handle and a map from the core, used by nothing that is
        // still to run (every list that evaluated it held a share).
        unsafe {
            let result = (ngx.release)(self.handle as *mut c_void);
            if !succeeded(result) {
                tracing::warn!(result = format_args!("{result:#x}"), "DLSS: a feature could not be released");
            }
            (ngx.destroy)(self.params as *mut Params);
        }
        RELEASED.fetch_add(1, Relaxed);
    }
}

/// A context the title made.
struct Context {
    flags: u32,
    max_render: [u32; 2],
    max_upscale: [u32; 2],
    feature: Mutex<FeatureSlot>,
    rr_feature: Mutex<FeatureSlot>,
    dispatches: AtomicU64,
    /// Made for FSR: the runtime's side ([`crate::fsr`]); none, for DLSS.
    fsr: Option<crate::fsr::Context>,
    /// Made for XeSS: the runtime's side ([`crate::xess`]).
    xess: Option<crate::xess::Context>,
}

/// Since the start: features made and released, the detour's answers that
/// were not the title's.
static CREATED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static FORCED: AtomicU64 = AtomicU64::new(0);
/// Since the last report: evaluations, failed evaluations or creations,
/// resets asked, dispatches with nothing recorded (no host list or
/// resource), dispatches without an exposure texture, queries by type
/// (phase count, jitter, memory, other), and descriptions not known.
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static RESETS: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static NO_EXPOSURE: AtomicU64 = AtomicU64::new(0);
static QUERIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// One snapshot so the overlay never mixes two dispatches during a resize.
static SIZES: AtomicU64 = AtomicU64::new(0);

fn pack_sizes(sizes: [u32; 4]) -> u64 {
    if sizes.iter().any(|&side| side == 0 || side > u16::MAX as u32) {
        return 0;
    }
    sizes.into_iter().fold(0, |bits, side| (bits << 16) | u64::from(side))
}

fn unpack_sizes(bits: u64) -> [u32; 4] {
    [48, 32, 16, 0].map(|shift| ((bits >> shift) & 0xffff) as u32)
}

pub(crate) fn dispatch_sizes() -> Option<[u32; 4]> {
    let bits = SIZES.load(Relaxed);
    (bits != 0).then(|| unpack_sizes(bits))
}

/// The jitter passed since the last report: x and y, least and most.
static JITTER: Mutex<Option<[f32; 4]>> = Mutex::new(None);
/// Diagnostics: the pre-exposure passed since the last report, least and
/// most, and how many were not finite.
#[cfg(feature = "diagnostics")]
static PRE_EXPOSURE: Mutex<Option<([f32; 2], u64)>> = Mutex::new(None);

/// Diagnostics: what a dispatch asks, as far as it stays the same from
/// frame to frame: the five resources (colour, depth, motion vectors,
/// exposure, output), the render and output sizes, a reset, and whether
/// the pre-exposure and the frame's time are finite and above 0.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Asked {
    resources: [usize; 5],
    sizes: [u32; 4],
    reset: bool,
    sound: [bool; 2],
}

/// Diagnostics: a line at each dispatch that asks something other than the
/// one before it ([`Asked`]), the first 200: the log then has the frame at
/// which the title changed a resource, asked a reset or passed a value no
/// evaluation can use (a picture that goes black and stays so after a
/// change of scene is one of these, or is not the upscaler's).
#[cfg(feature = "diagnostics")]
fn asked(now: Asked, pre_exposure: f32, frame_ms: f32) {
    static LAST: Mutex<Option<Asked>> = Mutex::new(None);
    static SAID: AtomicU64 = AtomicU64::new(0);
    {
        let mut p = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner());
        let p = p.get_or_insert(([f32::MAX, f32::MIN], 0));
        if pre_exposure.is_finite() {
            p.0 = [p.0[0].min(pre_exposure), p.0[1].max(pre_exposure)];
        } else {
            p.1 += 1;
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == Some(now) {
        return;
    }
    let first = last.is_none();
    *last = Some(now);
    drop(last);
    if first || SAID.fetch_add(1, Relaxed) >= 200 {
        return;
    }
    let [colour, depth, vectors, exposure, output] = now.resources;
    tracing::debug!(
        frame = crate::frame::current(),
        colour = format_args!("{colour:#x}"),
        depth = format_args!("{depth:#x}"),
        motion_vectors = format_args!("{vectors:#x}"),
        exposure = format_args!("{exposure:#x}"),
        output = format_args!("{output:#x}"),
        render = format_args!("{}x{}", now.sizes[0], now.sizes[1]),
        upscale = format_args!("{}x{}", now.sizes[2], now.sizes[3]),
        reset = now.reset,
        pre_exposure,
        frame_ms,
        "upscaler: a dispatch asks other than the one before it"
    );
}

fn header_type(desc: *const u8) -> u64 {
    // SAFETY: the title passes a description, its type first.
    unsafe { desc.cast::<u64>().read_unaligned() }
}

fn read<T: Copy>(desc: *const u8, offset: usize) -> T {
    // SAFETY: a field of the description the title passed, by the layout
    // of `ffx_upscale.h`.
    unsafe { desc.add(offset).cast::<T>().read_unaligned() }
}

/// `ffxCreateContext(context, description, allocator)`: a context for the
/// upscaler taken ([`upscaler_of`]), fixed for its life; with the title's
/// own taken (the title took the FidelityFX path itself), for the default.
/// A context is written whatever the runtime answered: the title does not
/// test the result (`gctx_ffx_fsr_create_context_q`).
pub extern "system" fn create_context(context: *mut *mut c_void, desc: *const u8, _alloc: *const c_void) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: create context");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != CREATE_UPSCALE {
        once_unknown("create", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    let upscaler = match upscaler_of(taken()) {
        OWN => [DLSS, FSR].into_iter().find(|&u| ready(u)).unwrap_or(DLSS),
        u => u,
    };
    let (fsr, xess, code) = match upscaler {
        FSR => {
            let (fsr, code) = crate::fsr::create(desc);
            (Some(fsr), None, code)
        }
        XESS => {
            let (xess, code) = crate::xess::create(desc);
            (None, Some(xess), code)
        }
        _ => (None, None, FFX_OK),
    };
    let ctx = Context {
        flags: read(desc, 0x10),
        max_render: [read(desc, 0x14), read(desc, 0x18)],
        max_upscale: [read(desc, 0x1C), read(desc, 0x20)],
        feature: Mutex::default(),
        rr_feature: Mutex::default(),
        dispatches: AtomicU64::new(0),
        fsr,
        xess,
    };
    tracing::info!(
        upscaler = name(upscaler),
        flags = format_args!("{:#x}", ctx.flags),
        hdr = ctx.flags & FFX_HDR != 0,
        depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0,
        auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0,
        max_render = format_args!("{}x{}", ctx.max_render[0], ctx.max_render[1]),
        max_upscale = format_args!("{}x{}", ctx.max_upscale[0], ctx.max_upscale[1]),
        "upscaler: the title made its FidelityFX context"
    );
    // SAFETY: the title's slot for the context.
    unsafe { context.write(Box::into_raw(Box::new(ctx)).cast()) };
    code
}

/// `ffxDestroyContext(context, allocator)`.
pub extern "system" fn destroy_context(context: *mut *mut c_void, _alloc: *const c_void) -> u32 {
    if context.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`; the title destroys it once.
    drop(unsafe { Box::from_raw(ctx.cast::<Context>()) });
    // SAFETY: the title's slot.
    unsafe { context.write(std::ptr::null_mut()) };
    tracing::debug!("upscaler: the title destroyed its FidelityFX context");
    FFX_OK
}

/// FSR's Halton number (`ffx_fsr3upscaler.cpp` `halton`).
fn halton(index: i32, base: i32) -> f32 {
    let (mut f, mut result) = (1.0f32, 0.0f32);
    let mut current = index;
    while current > 0 {
        f /= base as f32;
        result += f * (current % base) as f32;
        current = (current as f32 / base as f32).floor() as i32;
    }
    result
}

/// `ffxQuery(context, description)`: on an FSR context the runtime's
/// answer ([`crate::fsr::query`]), else answered here.
pub extern "system" fn query(context: *mut *mut c_void, desc: *mut u8) -> u32 {
    if desc.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = if context.is_null() { std::ptr::null_mut() } else { unsafe { context.read() } };
    if !ctx.is_null() {
        // SAFETY: made by `create_context`, alive until the title destroys
        // it.
        let ctx = unsafe { &*ctx.cast::<Context>() };
        if let Some(fsr) = &ctx.fsr
            && let Some(code) = crate::fsr::query(fsr, desc)
        {
            let i = match header_type(desc) {
                QUERY_PHASE_COUNT => 0,
                QUERY_JITTER_OFFSET => 1,
                _ => 2,
            };
            QUERIES[i].fetch_add(1, Relaxed);
            return code;
        }
    }
    let desc = desc.cast_const();
    match header_type(desc) {
        QUERY_PHASE_COUNT => {
            QUERIES[0].fetch_add(1, Relaxed);
            let render: u32 = read(desc, 0x10);
            let display: u32 = read(desc, 0x14);
            let out: *mut i32 = read(desc, 0x18);
            if render == 0 || out.is_null() {
                return FFX_PARAMETER;
            }
            // As FSR: 8 times the ratio of pixel areas.
            let count = (8.0f32 * (display as f32 / render as f32).powf(2.0)) as i32;
            // SAFETY: the title's out pointer.
            unsafe { out.write(count) };
            FFX_OK
        }
        QUERY_JITTER_OFFSET => {
            QUERIES[1].fetch_add(1, Relaxed);
            let index: i32 = read(desc, 0x10);
            let count: i32 = read(desc, 0x14);
            let (x, y): (*mut f32, *mut f32) = (read(desc, 0x18), read(desc, 0x20));
            if count <= 0 || x.is_null() || y.is_null() {
                return FFX_PARAMETER;
            }
            let i = index.rem_euclid(count) + 1;
            // SAFETY: the title's out pointers.
            unsafe {
                x.write(halton(i, 2) - 0.5);
                y.write(halton(i, 3) - 0.5);
            }
            FFX_OK
        }
        QUERY_GPU_MEMORY => {
            QUERIES[2].fetch_add(1, Relaxed);
            let out: *mut u64 = read(desc, 0x10);
            if out.is_null() {
                return FFX_PARAMETER;
            }
            // SAFETY: `FfxApiEffectMemoryUsage`: total, aliasable.
            unsafe {
                out.write_unaligned(0);
                out.add(1).write_unaligned(0);
            }
            FFX_OK
        }
        other => {
            QUERIES[3].fetch_add(1, Relaxed);
            once_unknown("query", other);
            FFX_UNKNOWN_DESCTYPE
        }
    }
}

fn once_unknown(call: &str, kind: u64) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!(call, kind = format_args!("{kind:#x}"), "DLSS: a FidelityFX description of a kind not answered (said once)");
    }
}

fn once_failed(what: &str, result: u32) {
    FAILED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::error!(
            what,
            result = format_args!("{result:#x}"),
            "DLSS: a call failed; the title's upscaled picture is not written (said once; counted)"
        );
    }
}

/// The perf-quality value for a render-to-output ratio. Ultra Quality (0.77) is told as MaxQuality: NGX has a value for
/// UltraQuality (4) but refuses to make a feature with it (0xBAD00010,
/// for DLSS and Ray Reconstruction alike), and takes any render size up to
/// the output's under MaxQuality.
fn perf_quality(ratio: f32) -> i32 {
    match ratio {
        r if r >= NATIVE => 5, // DLAA
        r if r >= 0.65 => 2,   // MaxQuality (0.667; Ultra Quality's 0.77 too)
        r if r >= 0.57 => 1,   // Balanced (0.58)
        r if r >= 0.49 => 0,   // MaxPerf (0.5)
        _ => 3,                // UltraPerformance (0.333)
    }
}

/// Makes a feature on `list` for a render size up to `render` and an output
/// of `output`.
fn make_feature(
    ngx: &Ngx,
    ctx: &Context,
    list: *mut c_void,
    request: FeatureRequest,
) -> Option<Feature> {
    let FeatureRequest { render, output, quality, auto_exposure, packed } = request;
    let _zone = larp_tracy::zone!("upscaler: make the feature");
    let mut params = std::ptr::null_mut();
    // SAFETY: the export; it writes the map's pointer.
    let result = unsafe { (ngx.allocate)(&mut params) };
    if !succeeded(result) || params.is_null() {
        once_failed("allocating a parameter map", result);
        return None;
    }
    let map = Map { params, layout: ngx.layout };
    let mut flags = 0;
    if ctx.flags & FFX_HDR != 0 {
        flags |= DLSS_IS_HDR;
    }
    if ctx.flags & FFX_DISPLAY_RESOLUTION_MV == 0 {
        flags |= DLSS_MV_LOW_RES;
    }
    if ctx.flags & FFX_MV_JITTERED != 0 {
        flags |= DLSS_MV_JITTERED;
    }
    if ctx.flags & FFX_DEPTH_INVERTED != 0 {
        flags |= DLSS_DEPTH_INVERTED;
    }
    if auto_exposure {
        flags |= DLSS_AUTO_EXPOSURE;
    }
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"Width", render[0]);
    map.set_u32(c"Height", render[1]);
    map.set_u32(c"OutWidth", output[0]);
    map.set_u32(c"OutHeight", output[1]);
    map.set_i32(c"PerfQualityValue", quality);
    map.set_i32(c"DLSS.Feature.Create.Flags", flags);
    map.set_i32(c"DLSS.Enable.Output.Subrects", 0);
    map.set_i32(c"FreeMemOnReleaseFeature", 1);
    let (feature_id, hints, preset_val) = if let Some(is_packed) = packed {
        map.set_i32(c"DLSS.Denoise.Mode", 1);
        map.set_i32(c"DLSS.Roughness.Mode", i32::from(is_packed));
        map.set_i32(c"DLSS.Use.HW.Depth", 1);
        (
            NGX_FEATURE_SUPER_SAMPLING_DENOISING,
            [
                c"RayReconstruction.Hint.Render.Preset.DLAA",
                c"RayReconstruction.Hint.Render.Preset.Quality",
                c"RayReconstruction.Hint.Render.Preset.Balanced",
                c"RayReconstruction.Hint.Render.Preset.Performance",
                c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
                c"RayReconstruction.Hint.Render.Preset.UltraQuality",
            ],
            crate::rr::preset(),
        )
    } else {
        (
            NGX_FEATURE_SUPER_SAMPLING,
            [
                c"DLSS.Hint.Render.Preset.DLAA",
                c"DLSS.Hint.Render.Preset.Quality",
                c"DLSS.Hint.Render.Preset.Balanced",
                c"DLSS.Hint.Render.Preset.Performance",
                c"DLSS.Hint.Render.Preset.UltraPerformance",
                c"DLSS.Hint.Render.Preset.UltraQuality",
            ],
            ngx.preset,
        )
    };
    for hint in hints {
        map.set_u32(hint, preset_val);
    }
    let mut handle = std::ptr::null_mut();
    // (What the feature takes of the card is in no pool of the account:
    // the system's figures around its making say it.)
    let memory = |when| {
        if let Some(host) = crate::host::host() {
            host.log_video_memory(when);
        }
    };
    memory(if packed.is_some() {
        "right before the DLSS Ray Reconstruction feature is made"
    } else {
        "right before the DLSS feature is made"
    });
    // SAFETY: an open host list, a map of the core's and its out pointer.
    let result = unsafe { (ngx.create)(list, feature_id, params, &mut handle) };
    memory(if packed.is_some() {
        "right after the DLSS Ray Reconstruction feature is made"
    } else {
        "right after the DLSS feature is made"
    });
    if !succeeded(result) || handle.is_null() {
        // SAFETY: a map from `allocate`.
        unsafe { (ngx.destroy)(params) };
        once_failed(if packed.is_some() { "creating Ray Reconstruction feature" } else { "creating the feature" }, result);
        return None;
    }
    CREATED.fetch_add(1, Relaxed);
    tracing::info!(
        render = format_args!("{}x{}", render[0], render[1]),
        output = format_args!("{}x{}", output[0], output[1]),
        perf_quality = quality,
        preset = preset_name(preset_val),
        flags = format_args!("{flags:#x}"),
        ray_reconstruction = packed.is_some(),
        packed_roughness = packed,
        "DLSS: feature made"
    );
    Some(Feature {
        handle: handle as usize,
        params: params as usize,
        render,
        output,
        quality,
        auto_exposure,
        packed,
        last_evaluated: AtomicU64::new(0),
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FeatureRequest {
    render: [u32; 2],
    output: [u32; 2],
    quality: i32,
    auto_exposure: bool,
    packed: Option<bool>,
}

/// Choose the NGX mode from the active rectangle, never the allocation ceiling.
/// A near-native or one-axis match is still super resolution.
fn feature_request(
    console: Console,
    native_output: Option<(u32, u32)>,
    maximum: [u32; 2],
    render: [u32; 2],
    output: [u32; 2],
    auto_exposure: bool,
) -> FeatureRequest {
    let native = render == output
        && !output.contains(&0)
        && native_allowed(console, DLSS, native_output)
        && (console == Console::SeriesX || native_output == Some((output[0], output[1])));
    let quality = match perf_quality(render[0] as f32 / output[0].max(1) as f32) {
        5 if !native => 2,
        mode => mode,
    };
    FeatureRequest {
        render: if native { render } else { std::array::from_fn(|i| maximum[i].min(output[i]).max(render[i])) },
        output,
        quality,
        auto_exposure,
        packed: None,
    }
}

struct FeatureSlot<T = Feature> {
    feature: Option<Arc<T>>,
    /// A refused creation is only retried with a different request.
    refused: Option<FeatureRequest>,
}

impl<T> Default for FeatureSlot<T> {
    fn default() -> Self {
        Self { feature: None, refused: None }
    }
}

fn ensure_feature(
    ngx: &Ngx,
    ctx: &Context,
    slot: &Mutex<FeatureSlot>,
    raw: *mut c_void,
    render: [u32; 2],
    request: FeatureRequest,
) -> (Option<Arc<Feature>>, bool) {
    let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
    if slot.feature.as_ref().is_some_and(|f| {
        f.output == request.output
            && f.quality == request.quality
            && render[0] <= f.render[0]
            && render[1] <= f.render[1]
            && (f.auto_exposure || !request.auto_exposure)
            && f.packed == request.packed
    }) {
        return (slot.feature.clone(), false);
    }
    slot.replace_incompatible(request, || {
        let _held = lock();
        make_feature(ngx, ctx, raw, request)
    })
}

impl<T> FeatureSlot<T> {
    fn replace_incompatible(&mut self, request: FeatureRequest, create: impl FnOnce() -> Option<T>) -> (Option<Arc<T>>, bool) {
        // A cached refusal must leave any prewarmed fallback intact.
        if self.refused == Some(request) {
            return (None, false);
        }
        // Retire the slot's share before allocating the replacement. The last
        // drop takes the NGX lock, so it must run before create acquires it.
        // Submitted lists retain their own shares until the GPU is done.
        drop(self.feature.take());
        self.feature = create().map(Arc::new);
        self.refused = self.feature.is_none().then_some(request);
        (self.feature.clone(), true)
    }
}

#[test]
fn replacing_a_feature_retires_only_the_slot_before_creation() {
    let request = FeatureRequest {
        render: [1280, 720], output: [1920, 1080], quality: 1, auto_exposure: true, packed: None,
    };
    for in_flight in [false, true] {
        let mut slot = FeatureSlot { feature: Some(Arc::new(1)), refused: None };
        let old = Arc::downgrade(slot.feature.as_ref().unwrap());
        let list = in_flight.then(|| slot.feature.clone().unwrap());
        let (new, attempted) = slot.replace_incompatible(request, || {
            assert_eq!(old.upgrade().is_some(), in_flight);
            Some(2)
        });
        assert!(attempted && new.as_deref() == Some(&2));
        drop(list);
        assert!(old.upgrade().is_none());
        let (failed, attempted) = slot.replace_incompatible(request, || None);
        assert!(failed.is_none() && attempted);
        slot.install_standby(&Some(Arc::new(3)));
        let (_, attempted) = slot.replace_incompatible(request, || panic!("cached refusal"));
        assert!(!attempted);
        assert_eq!(slot.feature.as_deref(), Some(&3));
    }
}

fn release_idle(slot: &Mutex<FeatureSlot>) -> bool {
    let feature = slot.lock().unwrap_or_else(|e| e.into_inner()).feature.take();
    feature.is_some()
}

/// Keep the DLSS Super Resolution feature resident in VRAM while DLSS Ray
/// Reconstruction is active (`LARP_DLSS_KEEP_SR`: default on; set `0`/`off`
/// to free SR when RR runs). Prevents synchronous NGX feature re-creation
/// freezes on cutscenes and black fades that briefly drop back from RR to SR
/// (credit: Xmarc / @recompdev).
fn keep_sr_with_rr() -> bool {
    static KEEP: OnceLock<bool> = OnceLock::new();
    *KEEP.get_or_init(|| crate::enabled_by_default("LARP_DLSS_KEEP_SR"))
}

// Tequila 94e3ef8: RR can first succeed well after dispatch one. Prepare
// SR on that creation if there's room and the fallback slot is vacant.
// Check vacancy under the same lock as creation so a concurrent SR
// evaluation can never lose its feature or its refusal history.
fn standby_request(rr: FeatureRequest, resident: bool, refused: Option<FeatureRequest>) -> Option<FeatureRequest> {
    let sr = FeatureRequest { packed: None, ..rr };
    (!resident && refused != Some(sr)).then_some(sr)
}

fn prewarm_room(budget: u64, used: u64) -> bool {
    budget >= 10 << 30 && budget.saturating_sub(used) >= 2 << 30
}

// Only the feature changes on success. A prior refusal belongs to the
// real SR request and must survive either outcome of this speculative one.
impl<T> FeatureSlot<T> {
    fn install_standby(&mut self, standby: &Option<Arc<T>>) {
        debug_assert!(self.feature.is_none());
        self.feature.clone_from(standby);
    }
}

// Adapted from vaststudios #672 (e52c97c1). Return the reset NGX actually
// used only on success. A failed RR attempt leaves SR's history independent.
fn evaluate_with_history(
    last_evaluated: &AtomicU64,
    dispatch: u64,
    reset: bool,
    evaluate: impl FnOnce(bool) -> u32,
) -> Result<bool, u32> {
    let reset = reset || last_evaluated.load(Relaxed).checked_add(1) != Some(dispatch);
    let result = evaluate(reset);
    if succeeded(result) {
        last_evaluated.store(dispatch, Relaxed);
        Ok(reset)
    } else {
        last_evaluated.store(0, Relaxed);
        Err(result)
    }
}

fn view_to_clip(planes: [f32; 2], fov: f32, aspect: f32, depth_inverted: bool) -> Option<[[f32; 4]; 4]> {
    let near = planes[0].min(planes[1]);
    let far = planes[0].max(planes[1]);
    if !(near > 0.0 && far > near && far.is_finite() && fov > 0.01 && fov < 3.1 && aspect > 0.1 && aspect < 10.0) {
        return None;
    }
    let sx = 1.0 / ((fov / 2.0).tan() * aspect);
    let sy = 1.0 / (fov / 2.0).tan();
    let (a, b) = if depth_inverted {
        (near / (far - near), near * far / (far - near))
    } else {
        (far / (near - far), near * far / (near - far))
    };
    Some([[sx, 0.0, 0.0, 0.0], [0.0, sy, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, b, 0.0]])
}

#[allow(clippy::too_many_arguments)]
fn set_eval_common(
    map: &Map,
    color: *mut c_void,
    out: *mut c_void,
    depth: *mut c_void,
    vectors: *mut c_void,
    exposure: Option<*mut c_void>,
    jitter: [f32; 2],
    scale: [f32; 2],
    render: [u32; 2],
    frame_ms: f32,
    pre_exposure: f32,
    reset: bool,
) {
    map.set_resource(c"Color", color);
    map.set_resource(c"Output", out);
    map.set_resource(c"Depth", depth);
    map.set_resource(c"MotionVectors", vectors);
    map.set_resource(c"ExposureTexture", exposure.unwrap_or(std::ptr::null_mut()));
    map.set_f32(c"Jitter.Offset.X", jitter[0]);
    map.set_f32(c"Jitter.Offset.Y", jitter[1]);
    map.set_f32(c"MV.Scale.X", if scale[0] == 0.0 { 1.0 } else { scale[0] });
    map.set_f32(c"MV.Scale.Y", if scale[1] == 0.0 { 1.0 } else { scale[1] });
    map.set_i32(c"Reset", i32::from(reset));
    map.set_f32(c"Sharpness", 0.0);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", render[0]);
    map.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", render[1]);
    map.set_f32(c"DLSS.Pre.Exposure", sanitize_pre_exposure(pre_exposure));
    map.set_f32(c"DLSS.Exposure.Scale", 1.0);
    map.set_f32(c"FrameTimeDeltaInMsec", frame_ms);
}

/// The title's pre-exposure where DLSS can use it (finite and above 0),
/// else 1: a NaN, an infinity, a 0 or a negative one would darken or blank
/// the picture DLSS hands back.
fn sanitize_pre_exposure(pre_exposure: f32) -> f32 {
    if pre_exposure.is_finite() && pre_exposure > 0.0 { pre_exposure } else { 1.0 }
}

/// A title resource's host copy, made readable as a draw's shader view is
/// (`draw.rs` `readable`): the title hands its upscaler inputs in a layout
/// shaders read them in.
fn input(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    input_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`input`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn input_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    resolved_input(list, resource, crate::resource::alias_of(resource))
}

fn resolved_input<'a>(
    list: &crate::host::HostList,
    resource: This,
    source: Option<This>,
) -> Option<&'a ID3D12Resource> {
    const NON_PIXEL_SHADER_RESOURCE: u32 = 0x40;
    if resource.is_null() {
        return None;
    }
    let aliased = source.is_some_and(|source| crate::texture::alias(list, resource, source));
    #[cfg(feature = "diagnostics")]
    if !aliased
        && let Some(t) = crate::resource::host_resource(resource)
        && crate::texture::title_written(t)
    {
        crate::texture::used(resource);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = aliased;
    crate::list::uses(list, resource, NON_PIXEL_SHADER_RESOURCE);
    crate::resource::host_resource(resource)
}

/// The output's host copy: the title hands its upscaler an output in the
/// unordered access layout.
fn output(list: &crate::host::HostList, resource: This) -> Option<*mut c_void> {
    output_resource(list, resource).map(ID3D12Resource::as_raw)
}

/// As [`output`], the host copy itself (for [`crate::fsr`]).
pub(crate) fn output_resource<'a>(list: &crate::host::HostList, resource: This) -> Option<&'a ID3D12Resource> {
    const UNORDERED_ACCESS: u32 = 0x8;
    if resource.is_null() {
        return None;
    }
    crate::list::uses(list, resource, UNORDERED_ACCESS);
    crate::resource::host_resource(resource)
}

// Adapted from ZerefDragnee1l's LarpCity #1558. The title can leave the
// reactive mask in its producer's UAV layout. input() tracks use, while
// transitions on title textures must be recorded as enhanced barriers.
const MASK_READ: u32 = 0x40; // D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
const MASK_OFFSET: usize = 0xD8;
const MASK_STATE: usize = MASK_OFFSET + std::mem::offset_of!(crate::ffx::Resource, state);
const _: () = assert!(MASK_STATE == 0x100);

/// RR and its SR fallback borrow the same title texture. Restore the
/// producer's layout once, including on a failed fallback's early return.
struct RestoreMask<F: Fn(u32, u32)> {
    transition: F,
    before: u32,
}

impl<F: Fn(u32, u32)> Drop for RestoreMask<F> {
    fn drop(&mut self) {
        (self.transition)(MASK_READ, self.before);
    }
}

fn reactive_input<T, F: Fn(u32, u32)>(
    state: Option<u32>,
    placed_alias: bool,
    transition: F,
    input: impl FnOnce() -> Option<T>,
) -> (Option<T>, Option<RestoreMask<F>>) {
    let Some(state) = state else { return (None, None) };
    let Some(before) = crate::ffx::texture_legacy_state(state) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                state = format_args!("{state:#x}"),
                "DLSS: skipping title reactive mask with unsupported texture state (said once)"
            );
        }
        return (None, None);
    };
    // For a format alias the input path copies into an untracked placed
    // texture in COMMON. The producer layout does not describe that copy.
    let restore = (!placed_alias && before & MASK_READ == 0).then(|| {
        transition(before, MASK_READ);
        RestoreMask { transition, before }
    });
    match input() {
        Some(resource) => (Some(resource), restore),
        None => (None, None), // drop any restore guard before returning
    }
}

/// `ffxDispatch(context, description)`: on an FSR context the runtime's
/// dispatch ([`crate::fsr::dispatch`]), else DLSS evaluated where the
/// title's list stands.
pub extern "system" fn dispatch(context: *mut *mut c_void, desc: *const u8) -> u32 {
    let _zone = larp_tracy::zone!("upscaler: evaluate");
    if context.is_null() || desc.is_null() {
        return FFX_PARAMETER;
    }
    if header_type(desc) != DISPATCH_UPSCALE {
        once_unknown("dispatch", header_type(desc));
        return FFX_UNKNOWN_DESCTYPE;
    }
    // SAFETY: the title's slot, holding what `create_context` wrote.
    let ctx = unsafe { context.read() };
    if ctx.is_null() {
        return FFX_PARAMETER;
    }
    // SAFETY: made by `create_context`, alive until the title destroys it.
    let ctx = unsafe { &*ctx.cast::<Context>() };
    let title_list = read::<usize>(desc, 0x10) as This;
    // `FfxApiResource`: the resource first, 0x30 bytes each.
    let resource = |offset: usize| read::<usize>(desc, offset) as This;
    let (color, depth, vectors, exposure, out) =
        (resource(0x18), resource(0x48), resource(0x78), resource(0xA8), resource(0x138));
    let title_mask = resource(MASK_OFFSET);
    let mut jitter: [f32; 2] = [read(desc, 0x168), read(desc, 0x16C)];
    if ctx.fsr.is_none() && NGX.get().is_some_and(|ngx| ngx.negate_jitter) {
        jitter = [-jitter[0], -jitter[1]];
    }
    let scale: [f32; 2] = [read(desc, 0x170), read(desc, 0x174)];
    let render: [u32; 2] = [read(desc, 0x178), read(desc, 0x17C)];
    let upscale: [u32; 2] = [read(desc, 0x180), read(desc, 0x184)];
    let frame_ms: f32 = read(desc, 0x190);
    let pre_exposure: f32 = read(desc, 0x194);
    let reset = read::<u8>(desc, 0x198) != 0;
    let dispatch_flags: u32 = read(desc, 0x1AC);
    if dispatch_flags != 0 && ctx.fsr.is_none() && ctx.xess.is_none() {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(flags = format_args!("{dispatch_flags:#x}"), "DLSS: a dispatch has FidelityFX flags DLSS has no input for (said once)");
        }
    }
    SIZES.store(pack_sizes([render[0], render[1], upscale[0], upscale[1]]), Relaxed);
    if upscale[0] > 0 && render[0] > 0 {
        crate::mip_bias::set_scale(Some(render[0] as f32 / upscale[0] as f32));
    }
    {
        let mut j = JITTER.lock().unwrap_or_else(|e| e.into_inner());
        let j = j.get_or_insert([f32::MAX, f32::MIN, f32::MAX, f32::MIN]);
        *j = [j[0].min(jitter[0]), j[1].max(jitter[0]), j[2].min(jitter[1]), j[3].max(jitter[1])];
    }
    {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::debug!(
                render = format_args!("{}x{}", render[0], render[1]),
                upscale = format_args!("{}x{}", upscale[0], upscale[1]),
                jitter = format_args!("{} {}", jitter[0], jitter[1]),
                motion_scale = format_args!("{} {}", scale[0], scale[1]),
                frame_ms,
                pre_exposure,
                reset,
                exposure_given = !exposure.is_null(),
                upscaler = if ctx.fsr.is_some() {
                    "FSR"
                } else if ctx.xess.is_some() {
                    "XeSS"
                } else {
                    "DLSS"
                },
                "upscaler: the title's first upscaler dispatch"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    asked(
        Asked {
            resources: [color, depth, vectors, exposure, out].map(|r| r as usize),
            sizes: [render[0], render[1], upscale[0], upscale[1]],
            reset,
            sound: [pre_exposure.is_finite() && pre_exposure > 0.0, frame_ms.is_finite() && frame_ms > 0.0],
        },
        pre_exposure,
        frame_ms,
    );
    if let Some(fsr) = &ctx.fsr {
        return crate::fsr::dispatch(fsr, ctx.flags, desc, title_list);
    }
    if let Some(xess) = &ctx.xess {
        let mut code = FFX_ERROR;
        let mut ran = false;
        crate::list::with_state(title_list, |list, state| {
            ran = true;
            let asked = crate::xess::Dispatch {
                color,
                depth,
                vectors,
                exposure,
                output: out,
                jitter,
                vectors_scale: scale,
                render,
                upscale,
                pre_exposure,
                reset,
            };
            if crate::xess::dispatch(xess, list, state, &asked).is_err() {
                return;
            }
            code = FFX_OK;
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth,
                    vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes: [read(desc, 0x19C), read(desc, 0x1A0)],
                    fov: read(desc, 0x1A4),
                    depth_inverted: ctx.flags & FFX_DEPTH_INVERTED != 0,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        });
        if !ran {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    list = format_args!("{:#x}", title_list as usize),
                    "XeSS: a dispatch recorded nothing; the list the title named has no host list (said once)"
                );
            }
        }
        return code;
    }
    let Some(ngx) = NGX.get() else { return FFX_ERROR };
    let mut evaluated_reset = None;
    let mut ran = false;
    let (title_color, title_depth, title_vectors) = (color, depth, vectors);
    let dispatch = ctx.dispatches.fetch_add(1, Relaxed) + 1;
    if reset {
        crate::rr::reset_guides(Some(crate::queue::presented() + 1));
    }
    crate::list::with_state(title_list, |list, state| {
        ran = true;
        // The colour's host copy once, for the upscaler and Ray Reconstruction both.
        let color_res = input_resource(list, title_color).cloned();
        let found = (color_res.as_ref().map(Interface::as_raw), input(list, depth), input(list, vectors), output(list, out));
        let (Some(color), Some(depth), Some(vectors), Some(out)) = found else {
            SKIPPED.fetch_add(1, Relaxed);
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::warn!(
                    colour = found.0.is_some(),
                    depth = found.1.is_some(),
                    motion_vectors = found.2.is_some(),
                    output = found.3.is_some(),
                    "DLSS: a dispatch recorded nothing; a resource the title named has no host copy (false), and the \
                     output keeps what it had (said once; counted)"
                );
            }
            return;
        };
        let exposure = input(list, exposure);
        let mask_state = (bias_mask::use_title()
            && !title_mask.is_null()
            && crate::resource::host_side(title_mask).is_some())
            .then(|| read::<u32>(desc, MASK_STATE));
        let mask_alias = mask_state.and_then(|_| crate::resource::alias_of(title_mask));
        let (reactive, restore_mask) = reactive_input(
            mask_state,
            mask_alias.is_some(),
            |from, to| crate::barriers::title_transition(list, title_mask as usize, u32::MAX, from, to),
            || resolved_input(list, title_mask, mask_alias).map(ID3D12Resource::as_raw),
        );
        if exposure.is_none() {
            NO_EXPOSURE.fetch_add(1, Relaxed);
        }
        let raw = list.list.as_raw();
        let auto_exposure = ctx.flags & FFX_AUTO_EXPOSURE != 0 || exposure.is_none();
        let native_output = BUDGETED_OUTPUT.get().copied().filter(|_| f32::from_bits(selection() as u32) == 1.0);
        let request = feature_request(crate::console::current(), native_output, ctx.max_render, render, upscale, auto_exposure);
        let hdr = ctx.flags & FFX_HDR != 0;
        let planes = [read(desc, 0x19C), read(desc, 0x1A0)];
        let fov = read(desc, 0x1A4);
        let depth_inverted = ctx.flags & FFX_DEPTH_INVERTED != 0;
        let sharpen_src = crate::sharpen::prepare_dlss_target(out, hdr);
        let dlss_out = sharpen_src.as_ref().map_or(out, |(r, _, _)| {
            list.keep(r);
            r.as_raw()
        });

        if let Some(guides) = crate::rr::gather(list, render, ctx.flags, color_res.as_ref()) {
            let request = FeatureRequest { packed: Some(guides.packed), ..request };
            let (feature, made) = ensure_feature(ngx, ctx, &ctx.rr_feature, raw, render, request);
            if let Some(feature) = feature {
                crate::cardzones::own(list, "layer: DLSS Ray Reconstruction");
                let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
                let wtv = guides.view.map(|v| v.world_to_view);
                let vtc = view_to_clip(planes, fov, render[0] as f32 / render[1].max(1) as f32, depth_inverted);
                let rr_reset = reset || crate::rr::switching(true);
                let rr_reactive = bias_mask::for_dispatch(true, reactive, guides.reactive.as_ref().map(Interface::as_raw));
                let result = {
                    let _held = lock();
                    evaluate_with_history(&feature.last_evaluated, dispatch, rr_reset, |reset| {
                        set_eval_common(&map, color, dlss_out, depth, vectors, exposure, jitter, scale, render, frame_ms, pre_exposure, reset);
                        map.set_resource(c"DLSS.Input.DiffuseAlbedo", guides.albedo.as_raw());
                        map.set_resource(c"DLSS.Input.SpecularAlbedo", guides.specular.as_raw());
                        map.set_resource(c"GBuffer.Normals", guides.normals.as_raw());
                        map.set_resource(c"GBuffer.Roughness", guides.roughness.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_resource(c"DLSSD.SpecularHitDistance", guides.hit.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", rr_reactive.unwrap_or(std::ptr::null_mut()));
                        map.set_resource(c"GBuffer.SpecularMvec", guides.specular_mv.as_ref().map_or(std::ptr::null_mut(), Interface::as_raw));
                        map.set_pointer(c"WorldToViewMatrix", wtv.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
                        map.set_pointer(c"ViewToClipMatrix", vtc.as_ref().map_or(std::ptr::null(), |m| m.as_ptr().cast()));
                        // SAFETY: open host list, live RR feature, guide textures and parameter map.
                        unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) }
                    })
                };
                state.after_foreign(list);
                list.hold(Box::new(feature));
                evaluated_reset = result.map_err(crate::rr::eval_failed).ok();
                if evaluated_reset.is_some() {
                    if !keep_sr_with_rr() {
                        release_idle(&ctx.feature);
                    } else if made && crate::enabled_by_default("LARP_RR_PREWARM_SR") {
                        let mut slot = ctx.feature.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(sr) = standby_request(request, slot.feature.is_some(), slot.refused)
                            && crate::cardmem::fresh_figures().is_some_and(|m| prewarm_room(m.budget, m.used))
                        {
                            let standby = {
                                let _held = lock();
                                make_feature(ngx, ctx, raw, sr).map(Arc::new)
                            };
                            // A speculative failure must not poison a real SR request.
                            slot.install_standby(&standby);
                            drop(slot);
                            state.after_foreign(list);
                            if let Some(feature) = standby {
                                list.hold(Box::new(feature));
                            }
                        }
                    }
                    crate::rr::took(true);
                    crate::rr::eval_succeeded();
                }
            } else {
                if made || guides.converted {
                    state.after_foreign(list);
                }
                crate::rr::creation_failed();
            }
        }

        if evaluated_reset.is_none() {
            if !crate::rr::ready() && release_idle(&ctx.rr_feature) {
                crate::rr::release_guides();
            }
            let (feature, made) = ensure_feature(ngx, ctx, &ctx.feature, raw, render, request);
            let Some(feature) = feature else {
                if made {
                    state.after_foreign(list);
                }
                return;
            };
            let map = Map { params: feature.params as *mut Params, layout: ngx.layout };
            crate::cardzones::own(list, "layer: DLSS upscale");
            let sr_reset = reset || crate::rr::switching(false);
            let sr_reactive = bias_mask::for_dispatch(false, reactive, None);
            let result = {
                let _held = lock();
                evaluate_with_history(&feature.last_evaluated, dispatch, sr_reset, |reset| {
                    set_eval_common(&map, color, dlss_out, depth, vectors, exposure, jitter, scale, render, frame_ms, pre_exposure, reset);
                    map.set_resource(c"DLSS.Input.Bias.Current.Color.Mask", sr_reactive.unwrap_or(std::ptr::null_mut()));
                    // SAFETY: an open host list, a live feature and its map.
                    unsafe { (ngx.evaluate)(raw, feature.handle as *const c_void, map.params, std::ptr::null()) }
                })
            };
            state.after_foreign(list);
            list.hold(Box::new(feature));
            evaluated_reset = result.map_err(|result| once_failed("evaluating", result)).ok();
            if evaluated_reset.is_some() {
                crate::rr::took(false);
            }
        }

        drop(restore_mask);
        if let Some(reset) = evaluated_reset {
            EVALUATED.fetch_add(1, Relaxed);
            RESETS.fetch_add(u64::from(reset), Relaxed);
            if dispatch == 1 {
                tracing::info!(
                    input = format_args!("{}x{}", render[0], render[1]),
                    output = format_args!("{}x{}", upscale[0], upscale[1]),
                    perf_quality = request.quality,
                    "DLSS: first frame evaluated"
                );
            }
            if let Some((src, strength, mode)) = sharpen_src {
                crate::sharpen::record_from(list, state, &src, out, hdr, strength, mode);
            }
            // The frame's depth, motion vectors and camera, for the frame
            // generated at its present.
            crate::dlssfg::dispatched(
                list,
                title_list,
                &crate::dlssfg::Dispatched {
                    depth: title_depth,
                    vectors: title_vectors,
                    render,
                    upscale,
                    vectors_scale: scale,
                    jitter,
                    reset,
                    planes,
                    fov,
                    depth_inverted,
                    vectors_jittered: ctx.flags & FFX_MV_JITTERED != 0,
                    vectors_at_output: ctx.flags & FFX_DISPLAY_RESOLUTION_MV != 0,
                },
            );
        }
    });
    if !ran {
        SKIPPED.fetch_add(1, Relaxed);
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::warn!(
                list = format_args!("{:#x}", title_list as usize),
                "DLSS: a dispatch recorded nothing; the list the title named has no host list, and the output keeps \
                 what it had (said once; counted)"
            );
        }
    }
    if evaluated_reset.is_some() {
        FFX_OK
    } else {
        crate::dlssfg::missed_upscale(ran.then_some(title_list));
        FFX_ERROR
    }
}

// SAFETY: two integers that name NGX objects; they are used under `LOCK`.
unsafe impl Send for Feature {}
// SAFETY: as above.
unsafe impl Sync for Feature {}

/// The report's line (diagnostics builds): what was counted since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if NGX.get().is_none() && !crate::fsr::ready() && !crate::xess::ready() {
        return;
    }
    let per = |v: &AtomicU64| v.swap(0, Relaxed) as f64 / frames;
    let jitter = JITTER.lock().unwrap_or_else(|e| e.into_inner()).take();
    let jitter = jitter.map_or("none".to_owned(), |j| format!("x {:.3}..{:.3}, y {:.3}..{:.3}", j[0], j[1], j[2], j[3]));
    let s = unpack_sizes(SIZES.load(Relaxed));
    let pre = PRE_EXPOSURE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let pre = pre.map_or("none".to_owned(), |(p, bad)| format!("{}..{}, {bad} not finite", p[0], p[1]));
    let fsr = crate::fsr::report(frames);
    let xess = crate::xess::report(frames);
    tracing::debug!(
        "  upscaler (LARP_UPSCALER) per frame: DLSS {:.2} evaluated, {:.2} failed, {:.2} resets, {:.2} dispatches \
         with nothing recorded (no host list or resource), {:.2} without an exposure texture; {fsr}; {xess}; queries {:.2} \
         phase counts, {:.2} jitters, {:.2} memory, {:.2} other; jitter passed {jitter}; pre-exposure passed {pre}; \
         last render {}x{}, output {}x{}; since the start {} DLSS features made, {} released, {} mode picks answered \
         with FidelityFX",
        per(&EVALUATED),
        per(&FAILED),
        per(&RESETS),
        per(&SKIPPED),
        per(&NO_EXPOSURE),
        per(&QUERIES[0]),
        per(&QUERIES[1]),
        per(&QUERIES[2]),
        per(&QUERIES[3]),
        s[0],
        s[1],
        s[2],
        s[3],
        CREATED.load(Relaxed),
        RELEASED.load(Relaxed),
        FORCED.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::{
        Console, DLSS, FSR, OWN, QUALITY, XESS, feature_request, scaled_size, native_allowed, perf_quality,
        resolved_scale, sanitize_pre_exposure,
    };

    #[test]
    fn frame_history_forwards_the_evaluated_reset_across_gaps_and_switches() {
        use super::{AtomicU64, evaluate_with_history};
        let sr = AtomicU64::new(0);
        let rr = AtomicU64::new(0);
        // The caller supplies the title reset or a change of mode. A gap
        // in this feature's dispatch numbers can also force a reset.
        for (feature, dispatch, requested, expected) in [
            (&sr, 1, false, false),
            (&sr, 2, false, false),
            (&sr, 4, false, true),
            (&sr, 5, false, false),
            (&sr, 6, true, true),
            (&rr, 7, true, true),
            (&rr, 8, false, false),
            (&sr, 9, true, true),
            (&sr, 10, false, false),
        ] {
            let published = evaluate_with_history(feature, dispatch, requested, |reset| {
                assert_eq!(reset, expected, "NGX dispatch {dispatch}");
                1
            });
            assert_eq!(published, Ok(expected), "generation dispatch {dispatch}");
        }
    }

    #[test]
    fn frame_history_only_publishes_the_successful_fallback() {
        use super::{AtomicU64, evaluate_with_history};
        const FAILED: u32 = 0xBAD0_0001;
        // A failed switch away from continuous SR must not reset SR.
        // Conversely, falling back from continuous RR must reset SR.
        for was_rr in [false, true] {
            let rr = AtomicU64::new(if was_rr { 5 } else { 4 });
            let sr = AtomicU64::new(if was_rr { 4 } else { 5 });
            let attempt = evaluate_with_history(&rr, 6, !was_rr, |reset| {
                assert_eq!(reset, !was_rr);
                FAILED
            });
            assert_eq!(attempt, Err(FAILED));
            assert_eq!(evaluate_with_history(&sr, 6, was_rr, |_| 1), Ok(was_rr));
            assert_eq!(evaluate_with_history(&sr, 7, false, |_| 1), Ok(false));
        }
        let sr = AtomicU64::new(5);
        assert_eq!(evaluate_with_history(&sr, 6, false, |_| FAILED), Err(FAILED));
        assert_eq!(evaluate_with_history(&sr, 7, false, |_| 1), Ok(true));
    }

    #[test]
    fn reactive_mask_missing_or_invalid_does_not_bind_or_transition() {
        // None covers an opt-out, null resource or absent host copy. The
        // unsupported state must not accidentally turn into COMMON.
        for state in [None, Some(0), Some(1 << 7), Some(1 << 6), Some(0x8000_0004), Some(2 | 4)] {
            let (input, restore) = super::reactive_input::<u32, _>(
                state,
                false,
                |_, _| panic!("unexpected barrier"),
                || panic!("unexpected input"),
            );
            assert_eq!(input, None);
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_alias_keeps_the_copy_destination_in_common() {
        let (input, restore) = super::reactive_input(
            Some(crate::ffx::STATE_UNORDERED_ACCESS),
            true,
            |_, _| panic!("producer state does not apply to the alias"),
            || Some(7),
        );
        assert_eq!(input, Some(7));
        assert!(restore.is_none());
    }

    #[test]
    fn reactive_mask_compute_read_needs_no_transition() {
        for state in [4, 4 | 8, 4 | 16] {
            let (input, restore) = super::reactive_input(
                Some(state),
                false,
                |_, _| panic!("unexpected barrier"),
                || Some(7),
            );
            assert_eq!(input, Some(7));
            assert!(restore.is_none());
        }
    }

    #[test]
    fn reactive_mask_scopes_both_evaluations_and_restores_on_early_exit() {
        use std::cell::RefCell;
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Step { Barrier(u32, u32), Lookup, Rr, Sr }
        use Step::*;
        for (state, before) in [(1, 0), (2, 8), (8, 0x80), (16, 0x800), (32, 0x400), (256, 4), (512, 0x10)] {
            for (found, rr_ok, sr_ready) in [(false, false, false), (true, true, false), (true, false, false), (true, false, true)] {
                let trace = RefCell::new(Vec::new());
                let execute = || {
                    let (input, restore) = super::reactive_input(
                        Some(state),
                        false,
                        |from, to| trace.borrow_mut().push(Barrier(from, to)),
                        || {
                            trace.borrow_mut().push(Lookup);
                            found.then_some(7)
                        },
                    );
                    if !found {
                        assert_eq!(input, None);
                        assert!(restore.is_none());
                        return;
                    }
                    assert_eq!(input, Some(7));
                    trace.borrow_mut().push(Rr);
                    if !rr_ok {
                        if !sr_ready {
                            return; // failure to create the fallback feature
                        }
                        trace.borrow_mut().push(Sr);
                    }
                    drop(restore);
                };
                execute();
                let mut expected = vec![Barrier(before, 0x40), Lookup];
                if found { expected.push(Rr); }
                if sr_ready { expected.push(Sr); }
                expected.push(Barrier(0x40, before));
                assert_eq!(trace.into_inner(), expected);
            }
        }
    }

    #[test]
    fn aligned_dlss_sizes_and_ngx_modes_do_not_depend_on_capacity() {
        for (scale, expected, mode) in [
            (1.0, (1920, 1080), 5), (0.77, (1472, 832), 2), (QUALITY, (1280, 720), 2),
            (0.58, (1120, 624), 1), (0.5, (960, 544), 0), (1.0 / 3.0, (640, 368), 3),
        ] {
            let (w, h) = scaled_size(1920, 1080, scale, DLSS);
            assert_eq!((w, h), expected);
            for console in [Console::SeriesS, Console::SeriesX] {
                let request = feature_request(console, Some((1920, 1080)), [1920, 1088], [w as u32, h as u32], [1920, 1080], true);
                assert_eq!(request.quality, mode);
                assert_eq!(request.render, [1920, 1080]);
            }
        }
        for backend in [FSR, XESS] {
            assert_eq!(scaled_size(1920, 1080, 0.5, backend), (960, 544));
        }
    }

    #[test]
    fn scaled_reflection_buffers_have_no_partial_tiles() {
        assert_eq!(scaled_size(3440, 1440, 0.58, DLSS), (2000, 832));
        assert_eq!(scaled_size(2560, 1440, 0.58, DLSS), (1488, 832));
        assert_eq!(scaled_size(3440, 1440, 0.6003, DLSS), (2064, 864));
        for (width, height) in [(1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
            for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
                let (w, h) = scaled_size(width, height, scale, DLSS);
                assert_eq!((w % 16, h % 16), (0, 0));
                assert!(w <= width && h <= height);
            }
            assert_eq!(scaled_size(width, height, 1.0, DLSS), (width, height));
        }
    }

    #[test]
    fn overlay_reads_one_complete_dispatch() {
        let sizes = [1707, 960, 2560, 1440];
        assert_eq!(super::unpack_sizes(super::pack_sizes(sizes)), sizes);
        assert_eq!(super::pack_sizes([1920, 0, 1920, 1080]), 0);
        assert_eq!(super::pack_sizes([65536, 720, 1920, 1080]), 0);
    }

    #[test]
    fn series_s_native_requires_checked_pools_dlss_and_an_exact_supported_output() {
        let s = Console::SeriesS;
        for (w, h) in [(1280, 720), (1280, 800), (1664, 936), (1680, 1050), (1920, 1080), (1920, 1200), (2560, 1440)] {
            assert_eq!(resolved_scale(1.0, s, DLSS, Some((w, h))), 1.0);
            assert_eq!(scaled_size(w as i32, h as i32, 1.0, DLSS), (w as i32, h as i32));
        }
        for output in [None, Some((0, 0)), Some((2560, 1600)), Some((3840, 2160))] {
            assert!(!native_allowed(s, DLSS, output));
            assert_eq!(resolved_scale(1.0, s, DLSS, output), QUALITY);
        }
        let ok = Some((1280, 720));
        for backend in [OWN, FSR, XESS] {
            assert_eq!(resolved_scale(1.0, s, backend, ok), QUALITY);
        }
        for scale in [0.98, 0.99] {
            assert_eq!(resolved_scale(scale, s, DLSS, ok), QUALITY);
        }
        for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
            assert_eq!(resolved_scale(scale, s, DLSS, None), scale);
        }
        assert_eq!(resolved_scale(1.0, Console::SeriesX, DLSS, None), 1.0);
        assert_eq!(resolved_scale(1.0, Console::SeriesX, FSR, None), 1.0);
    }

    #[test]
    fn series_s_ngx_does_not_infer_dlaa_from_capacity_or_width_alone() {
        let output = [1280, 720];
        for render in [[1280, 704], [1264, 720], [848, 480]] {
            let request = feature_request(Console::SeriesS, Some((1280, 720)), output, render, output, false);
            assert_eq!(request.quality, 2);
        }
        for budget in [None, Some((1280, 800))] {
            let request = feature_request(Console::SeriesS, budget, output, output, output, false);
            assert_eq!(request.quality, 2);
        }
    }

    #[test]
    fn early_mip_scale_tracks_only_dlss_then_uses_the_aligned_width() {
        let selected = |backend: u32| (u64::from(backend) << super::UPSCALER_SHIFT) | u64::from(QUALITY.to_bits());
        assert_eq!(super::dlss_mip_scale(selected(DLSS), None), Some(QUALITY));
        let measured = 848.0 / 1280.0;
        assert_eq!(super::dlss_mip_scale(selected(DLSS), Some(measured)), Some(measured));
        for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(super::dlss_mip_scale(selected(DLSS), Some(invalid)), None);
        }
        for backend in [OWN, FSR, XESS] {
            assert_eq!(super::dlss_mip_scale(selected(backend), None), None);
            assert_eq!(super::dlss_mip_scale(selected(backend), Some(measured)), None);
        }
    }

    #[test]
    fn late_rr_creation_only_prepares_a_vacant_non_refused_sr_request() {
        let output = [1920, 1080];
        let sr = feature_request(Console::SeriesX, None, output, [1280, 720], output, true);
        for packed in [true, false] {
            let rr = super::FeatureRequest { packed: Some(packed), ..sr };
            assert!(super::standby_request(rr, false, None) == Some(sr));
            assert!(super::standby_request(rr, true, None).is_none());
            assert!(super::standby_request(rr, false, Some(sr)).is_none());
            let other = super::FeatureRequest { quality: 0, ..sr };
            let refused = Some(other);
            assert!(super::standby_request(rr, false, refused) == Some(sr));
            let mut slot = super::FeatureSlot { feature: None, refused };
            slot.install_standby(&None);
            assert!(slot.feature.is_none() && slot.refused == refused);
            slot.install_standby(&Some(std::sync::Arc::new(sr)));
            assert!(slot.feature.as_deref() == Some(&sr));
            assert!(super::standby_request(other, false, slot.refused).is_none());
        }
    }

    #[test]
    fn sr_prewarm_respects_budget_and_available_room() {
        assert!(!super::prewarm_room(8 << 30, 1 << 30));
        assert!(!super::prewarm_room(11 << 30, 10 << 30));
        assert!(!super::prewarm_room(11 << 30, 12 << 30));
        assert!(super::prewarm_room(11 << 30, 9 << 30));
    }

    #[test]
    fn sanitize_pre_exposure_guards_non_finite_and_non_positive() {
        assert_eq!(sanitize_pre_exposure(0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-0.0), 1.0);
        assert_eq!(sanitize_pre_exposure(-2.5), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NAN), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::INFINITY), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::NEG_INFINITY), 1.0);
        assert_eq!(sanitize_pre_exposure(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
        assert_eq!(sanitize_pre_exposure(0.25), 0.25);
        assert_eq!(sanitize_pre_exposure(4.0), 4.0);
    }

    /// Each mode's render width on the title's grid, at the common output
    /// widths, gives that mode's perf-quality value.
    #[test]
    fn perf_quality_by_mode_on_the_grid() {
        let modes = [(1.0, 5), (0.77, 2), (2.0 / 3.0, 2), (0.58, 1), (0.5, 0), (1.0 / 3.0, 3)];
        for output in [1280, 1920, 2560, 3440, 3840] {
            for (scale, expected) in modes {
                let lines = (f64::from(output) * scale / 16.0 + 0.5).floor() as i32;
                let width = lines.min(output / 16).max(1) * 16;
                assert_eq!(perf_quality(width as f32 / output as f32), expected, "{output} at {scale}");
            }
        }
    }
}
