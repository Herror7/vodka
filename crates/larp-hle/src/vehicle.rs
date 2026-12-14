//! Vehicle seat detection, camera auto-center hold (`auto` / `off` / `on`),
//! and Cinematic Camera detection for mouse and keyboard on retail build
//! 1.0.2.1 (`b99f876b`, RVAs from preferred base `0x140000000`).
//!
//! - Seat detection (`Driver` land vehicles, `BoatDriver` boats/watercraft,
//!   `AircraftPilot` planes/helicopters/blimps, `Passenger`, `None`): read
//!   purely from ECS component state so `gameinput::mnk` can apply per-seat
//!   driving, boat-jump, and aircraft-yaw ergonomics.
//! - Vehicle camera auto-center (`VehicleAutoCenter = auto | off | on`,
//!   `F8` cycles live): hooks `0x1407c5ee1 -> 0x140b69900`; `auto` holds the
//!   camera free for 1.5 s after mouse motion before letting the title center
//!   behind the vehicle (GTA V PC feel).
//! - Cinematic Camera detection (`camCinematicDirector` / dominant rendered
//!   director): lets `gameinput::mnk` yield `Space` back to `X` (Auto Drive)
//!   and keep `LMB`/`RMB` on `RT`/`LT` for `SPEED 1 / 2 / 3` prompts.

use std::cell::RefCell;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use larp_loader::callhook::{self, Regs};

const BUILD_1_0_2_1: &str = "b99f876b74d4a77f";

const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
const USER_PAUSE: usize = 0x0abb_e2e0;
const MENU_PAUSE: usize = 0x0abb_e2e1;
const SYS_PAUSE: usize = 0x0744_6278;
const LOCAL_PLAYER: usize = 0x0ab5_6e38;

/// Follow camera's call to its auto-center update (`0x1407c5ee1: call 0x140b69900`).
const AUTO_CENTER_CALL_SITE: usize = 0x007c_5ee1;
const AUTO_CENTER_UPDATE: usize = 0x00b6_9900;

/// `camInterface` camera director globals (`0x145715680`, `0x144e747b0`, `0x1450ea1c0`):
const CAM_GAMEPLAY_DIRECTOR: usize = 0x099f_ece8;
const CAM_CINEMATIC_DIRECTOR: usize = 0x098c_1470;
const CAM_CINEMATIC_ALT_DIRECTOR: usize = 0x098c_1478;
const CAM_DOMINANT_DIRECTOR: usize = 0x098c_14e8;
/// `camBaseDirector::m_RenderState` (`0=rendering, 1=in, 2=out, 3=not rendering`).
const CAM_DIR_RENDER_STATE_OFF: u64 = 0x258;
const CAM_DIR_PAUSED_OFF: u64 = 0x25e;

/// Hold the vehicle camera free for 1.5 s after mouse motion in `auto` mode.
const AUTO_CENTER_IDLE_DELAY_US: u64 = 1_500_000;

const ENTITY_TYPE_VEHICLE: u8 = 2;
const ENTITY_TYPE_PED: u8 = 3;
const INVALID_HANDLE_IDX: u32 = 0x0001_ffff;
/// Vehicle model info (`[veh + 0x20]`): `(u8 [+0x99] & 7) == 5` is a vehicle;
/// `u32 [+0x1dc]` is `eVehicleType`: `0=car, 1=plane, 2=quad, 5=heli, 6=blimp,
/// 7=bike, 8=bicycle, 9..=11=boat, 12..=13=train`.
const MODEL_TYPE_MASK: u8 = 0x07;
const MODEL_TYPE_VEHICLE: u8 = 5;
const VEH_MODEL_TYPE_OFF: u64 = 0x1dc;
const VEH_TYPE_AIRCRAFT_MASK: u32 = 0x62;
const VEH_TYPE_BOAT_MASK: u32 = 0x0e00;

const PED_COMP_STRIDE: usize = 0x0abb_eecc;
const PED_COMP_MAP: usize = 0x0abb_eed8;
const PED_COMP_POOLS: usize = 0x0abb_eee8;
const PED_COMP_VEH_ALT: usize = 0x46;
const PED_COMP_VEHICLE: usize = 0x47;
const PED_IN_VEHICLE_BIT: u32 = 0x20;
const PED_POOL: usize = 0x0abb_6918;
const ENTITY_POOL_PED: usize = 0x0abb_e7d8;
const GLOBAL_COMP_REGISTRY: usize = 0x0abb_f3b0;
const GLOBAL_COMP_REG_STRIDE: usize = 0x238;
const VEH_SEAT_COMP_SLOT_OFF: usize = 0x77;
/// Vehicle ECS component table (`0x144db6340`) & tag manager (`0x1401a2a90`, `0x144efb330`):
/// GTA VI checks `joaat("wheelchair")` (`0xb9c8d333`) in component `0x0d` (`+0x680` bitset)
/// 21 times in its own vehicle input dispatcher (`0x1412ae4e0`) to suppress driving controls.
const VEH_COMP_STRIDE: usize = 0x0abb_dfe4;
const VEH_COMP_MAP: usize = 0x0abb_dff0;
const VEH_COMP_POOLS: usize = 0x0abb_e000;
const VEH_COMP_TAGS: usize = 0x0d;
const VEH_TAGS_BITSET_OFF: u64 = 0x680;
const VEH_TAG_MGR: usize = 0x0856_6280;
const VEH_TAG_WHEELCHAIR: u32 = 0xb9c8_d333;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutoCenterMode {
    /// Never auto-center the vehicle camera.
    Off = 0,
    /// Hold the vehicle camera free for 1.5 s after mouse motion (GTA V PC feel).
    #[default]
    Auto = 1,
    /// Stock console auto-center behavior.
    On = 2,
}

impl AutoCenterMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "never" => Some(Self::Off),
            "auto" | "delay" | "pc" => Some(Self::Auto),
            "1" | "on" | "true" | "yes" | "stock" => Some(Self::On),
            _ => None,
        }
    }

    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::Auto,
            _ => Self::On,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

/// Where the local player sits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seat {
    #[default]
    None,
    Driver,
    BoatDriver,
    AircraftPilot,
    Passenger,
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static AC_AFTER: AtomicUsize = AtomicUsize::new(0);
static AC_HOOKED: AtomicBool = AtomicBool::new(false);
static KEYBOARD_DRIVING: AtomicBool = AtomicBool::new(false);
static AUTO_CENTER_MODE: AtomicU8 = AtomicU8::new(AutoCenterMode::Auto as u8);
static LAST_MOUSE_MOVE_US: AtomicU64 = AtomicU64::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

/// Records live mouse motion for `VehicleAutoCenter = auto` (1.5 s hold).
pub fn note_mouse_motion() {
    if AC_HOOKED.load(Ordering::Relaxed)
        && AUTO_CENTER_MODE.load(Ordering::Relaxed) == AutoCenterMode::Auto as u8
    {
        LAST_MOUSE_MOVE_US.store(now_us(), Ordering::Relaxed);
    }
}

/// Whether the vehicle camera auto-center call hook is installed (`F8` cycling available).
pub fn auto_center_hook_active() -> bool {
    AC_HOOKED.load(Ordering::Relaxed)
}

fn should_bypass_auto_center_at(mode: AutoCenterMode, last_move_us: u64, now: u64) -> bool {
    match mode {
        AutoCenterMode::Off => true,
        AutoCenterMode::On => false,
        AutoCenterMode::Auto => {
            last_move_us != 0 && now.saturating_sub(last_move_us) < AUTO_CENTER_IDLE_DELAY_US
        }
    }
}

fn should_bypass_auto_center() -> bool {
    let mode = AutoCenterMode::from_u8(AUTO_CENTER_MODE.load(Ordering::Relaxed));
    should_bypass_auto_center_at(mode, LAST_MOUSE_MOVE_US.load(Ordering::Relaxed), now_us())
}

/// Updates the live vehicle camera auto-center mode (`F10 -> Controls`).
pub fn set_auto_center_mode(mode: AutoCenterMode) {
    AUTO_CENTER_MODE.store(mode as u8, Ordering::Release);
}

/// Cycles vehicle camera auto-center mode live (`F8`: `auto -> off -> on -> auto`).
pub fn cycle_auto_center() -> AutoCenterMode {
    let mut cur = AUTO_CENTER_MODE.load(Ordering::Acquire);
    let next = loop {
        let next_mode = match AutoCenterMode::from_u8(cur) {
            AutoCenterMode::Auto => AutoCenterMode::Off,
            AutoCenterMode::Off => AutoCenterMode::On,
            AutoCenterMode::On => AutoCenterMode::Auto,
        };
        match AUTO_CENTER_MODE.compare_exchange_weak(
            cur,
            next_mode as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => break next_mode,
            Err(observed) => cur = observed,
        }
    };
    tracing::info!(
        mode = next.as_str(),
        "vehicle controls: camera auto-center cycled (F8)"
    );
    next
}

thread_local! {
    /// Active bypassed auto-center calls on this thread: `(real_ret, ac, heading, pitch)`.
    static AC_CALLS: RefCell<Vec<(u64, u64, f32, f32)>> = const { RefCell::new(Vec::new()) };
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

fn ptr_ok_u16(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 1) == 0
}

/// Keyboard driving / per-seat overrides are enabled (and build matched).
pub fn keyboard_driving() -> bool {
    KEYBOARD_DRIVING.load(Ordering::Relaxed)
}

/// Updates keyboard driving live (`F10 -> Controls`, when build is hooked).
pub fn set_keyboard_driving(on: bool) {
    if BASE.load(Ordering::Acquire) != 0 {
        KEYBOARD_DRIVING.store(on, Ordering::Relaxed);
    }
}

/// Installs vehicle seat + auto-center support on build 1.0.2.1 for active
/// keyboard controls or a controller-only camera override. Call before launch.
pub fn install_for(blake3_hex: &str, base: usize) {
    let Some(cfg) = crate::modules::gameinput::mnk::vehicle_settings() else {
        return;
    };
    if !blake3_hex.to_ascii_lowercase().starts_with(BUILD_1_0_2_1) {
        tracing::warn!(
            "vehicle controls: not for this build, keyboard driving and auto-center stay off"
        );
        return;
    }
    // Always record `BASE` and install the auto-center hook when `bindings.ini` is
    // active so `KeyboardDriving` and `VehicleAutoCenter` toggle 100% live in F10.
    BASE.store(base, Ordering::Release);
    AUTO_CENTER_MODE.store(cfg.auto_center as u8, Ordering::Release);
    if cfg.keyboard_driving {
        KEYBOARD_DRIVING.store(true, Ordering::Relaxed);
        tracing::info!(
            "vehicle controls: keyboard driving on (W/S gas/brake, Space handbrake / boat jump, Q/E aircraft yaw, F5 on-foot toggle)"
        );
    }
    // SAFETY: image of build 1.0.2.1 before title threads start.
    unsafe { install_auto_center(base, cfg.auto_center) };
}

/// # Safety
/// `base` is the mapped title image of build 1.0.2.1 and no title thread runs yet.
unsafe fn install_auto_center(base: usize, mode: AutoCenterMode) {
    let stub = match callhook::after_stub(ac_returned) {
        Ok(stub) => stub,
        Err(e) => {
            tracing::warn!(error = %e, "vehicle controls: auto-center not hooked (after_stub failed)");
            return;
        }
    };
    AC_AFTER.store(stub, Ordering::Relaxed);
    // SAFETY: `redirect_call` checks the 5 bytes match before patching.
    match unsafe {
        callhook::redirect_call(
            base + AUTO_CENTER_CALL_SITE,
            base + AUTO_CENTER_UPDATE,
            ac_entered,
        )
    } {
        Ok(()) => {
            AC_HOOKED.store(true, Ordering::Release);
            tracing::info!(
                mode = mode.as_str(),
                "vehicle controls: camera auto-center hook installed (F8 cycles auto/off/on)"
            );
        }
        Err(e) => {
            tracing::warn!(
                error = %e,
                "vehicle controls: auto-center call not hooked, stock auto-center stays"
            );
        }
    }
}

unsafe extern "C" fn ac_entered(regs: *mut Regs) {
    // SAFETY: `callhook`'s saved registers and return slot.
    let regs = unsafe { &mut *regs };
    let Ok(Some((heading, pitch))) = std::panic::catch_unwind(|| auto_center_state(regs.rcx, regs.rdx))
    else {
        return;
    };
    let after = AC_AFTER.load(Ordering::Relaxed);
    if after == 0 {
        return;
    }
    AC_CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rcx, heading, pitch)));
    regs.ret = after as u64;
}

unsafe extern "C" fn ac_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, ac, heading, pitch)) = AC_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_stub`'s return slot.
    unsafe { *slot = ret };
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `ac` was pointer-checked in `auto_center_state` on this same thread.
        unsafe { hold_auto_center(ac, heading, pitch) };
    });
}

/// Reads the current heading and pitch followed by `camFollowAutoCenter` at `ac`
/// when auto-centering should be bypassed (`flag == 0` and player seated in a vehicle).
fn auto_center_state(ac: u64, flag: u64) -> Option<(f32, f32)> {
    if !should_bypass_auto_center() || (flag & 0xff) != 0 || !ptr_ok(ac) || seat() == Seat::None {
        return None;
    }
    // SAFETY: `ac + 0xd8` and `ac + 0xe0` hold pointers to the current heading and
    // pitch floats (verified in `0x140b69900` `camFollowAutoCenter::Update`), each checked.
    let (h, p) = unsafe {
        let h_ptr = ((ac + 0xd8) as *const u64).read_unaligned();
        let p_ptr = ((ac + 0xe0) as *const u64).read_unaligned();
        if !ptr_ok(h_ptr) || !ptr_ok(p_ptr) {
            return None;
        }
        (
            (h_ptr as *const f32).read_unaligned(),
            (p_ptr as *const f32).read_unaligned(),
        )
    };
    (h.is_finite() && p.is_finite()).then_some((h, p))
}

/// Places a 0x1c-byte damped spring at rest at `val`.
///
/// # Safety
/// `spring` points to a valid damped-spring subobject inside `camFollowAutoCenter`.
unsafe fn reset_spring(spring: *mut u8, val: f32) {
    // SAFETY: forwarded from caller.
    unsafe {
        spring.cast::<f32>().write_unaligned(val);
        spring.add(0x04).cast::<f32>().write_unaligned(0.0);
        spring.add(0x10).cast::<f32>().write_unaligned(val);
        spring.add(0x18).cast::<f32>().write_unaligned(1.0);
    }
}

/// Holds `camFollowAutoCenter`'s outputs at `(heading, pitch)` with its springs at rest,
/// matching `0x140b69900` (`Update`) and `0x140b6a610` (`Reset`) without touching internal pointers.
///
/// # Safety
/// `ac` is the live `camFollowAutoCenter` whose `Update` just returned.
unsafe fn hold_auto_center(ac: u64, heading: f32, pitch: f32) {
    let out = [heading, pitch, 0.0f32, 0.0f32];
    // SAFETY: `ac` was validated by `ptr_ok`; `out_ptr` is validated before writing.
    unsafe {
        let out_ptr = ((ac + 0xe8) as *const u64).read_unaligned();
        if ptr_ok(out_ptr) {
            (out_ptr as *mut [f32; 4]).write_unaligned(out);
        }
        let a = ac as *mut u8;
        a.add(0xf0).cast::<[f32; 4]>().write_unaligned(out);
        reset_spring(a.add(0x48), 0.0);
        reset_spring(a.add(0x64), 0.0);
        reset_spring(a.add(0x80), heading);
        reset_spring(a.add(0x9c), pitch);
        a.add(0x178).cast::<f32>().write_unaligned(0.0);
    }
}

fn in_play(base: usize) -> bool {
    if crate::mouselook::map_active() {
        return false;
    }
    // SAFETY: `.data` globals of build 1.0.2.1.
    unsafe {
        *((base + UI_FRONTEND_ACTIVE) as *const u8) == 0
            && *((base + USER_PAUSE) as *const u8) == 0
            && *((base + MENU_PAUSE) as *const u8) == 0
            && *((base + SYS_PAUSE) as *const u8) == 0
            && ((base + LOCAL_PLAYER) as *const u64).read_unaligned() != 0
    }
}

/// Whether the supported title has a local player and gameplay input is active.
pub(crate) fn in_world() -> bool {
    let base = BASE.load(Ordering::Acquire);
    base != 0 && in_play(base)
}

/// Where the local player sits (`None` on foot, out of play, or unhooked).
pub fn seat() -> Seat {
    static LAST: AtomicU8 = AtomicU8::new(0);
    static LAST_WHEELCHAIR: AtomicBool = AtomicBool::new(false);
    let base = BASE.load(Ordering::Acquire);
    let (seat, veh_type, wheelchair) = if base == 0 || !in_play(base) {
        (Seat::None, None, false)
    } else {
        // SAFETY: build 1.0.2.1 local player & ECS state, pointer-checked at every step.
        unsafe {
            let player = ((base + LOCAL_PLAYER) as *const u64).read_unaligned();
            if !ptr_ok(player) {
                (Seat::None, None, false)
            } else {
                let handle = ((player + 0x9c) as *const u32).read_unaligned();
                match vehicle_ped_is_in(base, player, handle) {
                    None => (Seat::None, None, false),
                    Some(veh) if is_driver_of(base, veh, player) => {
                        let vt = vehicle_model_type(veh);
                        // Wheelchairs keep the player in seat 0 while using on-foot
                        // LT/RT aim & shoot controls (matching `0x144efb330`); report
                        // `Passenger` so driving remaps stay off and auto-center holds.
                        if is_wheelchair_veh(base, veh) {
                            (Seat::Passenger, vt, true)
                        } else {
                            (classify_driver_seat(vt), vt, false)
                        }
                    }
                    Some(veh) => (Seat::Passenger, vehicle_model_type(veh), false),
                }
            }
        }
    };
    let code = seat as u8;
    if LAST.swap(code, Ordering::Relaxed) != code {
        tracing::debug!(?seat, ?veh_type, wheelchair, "vehicle controls: seat changed");
    }
    if LAST_WHEELCHAIR.swap(wheelchair, Ordering::Relaxed) != wheelchair && wheelchair {
        tracing::info!(
            ?veh_type,
            "vehicle controls: wheelchair detected, keeping on-foot LT/RT aim and shoot"
        );
    }
    seat
}

unsafe fn director_rendering(dir: u64, dominant: u64) -> bool {
    if !ptr_ok(dir) {
        return false;
    }
    if dir == dominant {
        return true;
    }
    // SAFETY: pointer-checked `camBaseDirector*`.
    unsafe {
        let render_state = ((dir + CAM_DIR_RENDER_STATE_OFF) as *const u32).read_unaligned();
        let paused = ((dir + CAM_DIR_PAUSED_OFF) as *const u8).read();
        paused == 0 && render_state < 3
    }
}

unsafe fn cinematic_camera_active_in(base: usize) -> (bool, &'static str) {
    // SAFETY: `.data` globals of build 1.0.2.1 (or test arena).
    unsafe {
        let dominant = ((base + CAM_DOMINANT_DIRECTOR) as *const u64).read_unaligned();
        let gameplay = ((base + CAM_GAMEPLAY_DIRECTOR) as *const u64).read_unaligned();
        let cin_a = ((base + CAM_CINEMATIC_DIRECTOR) as *const u64).read_unaligned();
        let cin_b = ((base + CAM_CINEMATIC_ALT_DIRECTOR) as *const u64).read_unaligned();
        if director_rendering(cin_a, dominant) {
            return (true, "cinematic_1470");
        }
        if director_rendering(cin_b, dominant) {
            return (true, "cinematic_1478");
        }
        if ptr_ok(dominant) && ptr_ok(gameplay) && dominant != gameplay {
            return (true, "non_gameplay");
        }
        (false, "gameplay")
    }
}

/// Whether GTA VI's vehicle Cinematic Camera (`camCinematicDirector`) or a non-gameplay
/// camera director is currently active.
pub fn is_cinematic_camera_active() -> bool {
    static LAST: AtomicBool = AtomicBool::new(false);
    let base = BASE.load(Ordering::Acquire);
    let (active, src) = if base == 0 || !in_play(base) {
        (false, "inactive")
    } else {
        // SAFETY: `BASE` is set only for build 1.0.2.1.
        unsafe { cinematic_camera_active_in(base) }
    };
    if LAST.swap(active, Ordering::Relaxed) != active {
        tracing::debug!(active, src, "vehicle controls: cinematic camera changed");
    }
    active
}

/// True only when one of the dedicated `camCinematicDirector` instances (`0x098c_1470`
/// or `0x098c_1478`) is actively rendering (excludes scripted minigame directors).
pub fn is_true_cinematic_camera_active() -> bool {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || !in_play(base) {
        return false;
    }
    // SAFETY: `BASE` is set only for build 1.0.2.1; director globals lie in `.data`.
    unsafe {
        let dominant = ((base + CAM_DOMINANT_DIRECTOR) as *const u64).read_unaligned();
        let cin_a = ((base + CAM_CINEMATIC_DIRECTOR) as *const u64).read_unaligned();
        let cin_b = ((base + CAM_CINEMATIC_ALT_DIRECTOR) as *const u64).read_unaligned();
        director_rendering(cin_a, dominant) || director_rendering(cin_b, dominant)
    }
}

unsafe fn ecs_slot_with_size(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<(u64, u64)> {
    if ent_idx >= 0x1_0000
        || stride == 0
        || stride > 0x400
        || comp_id >= stride
        || !ptr_ok_u16(map)
        || !ptr_ok(pools)
    {
        return None;
    }
    // SAFETY: pointer-checked tables, `comp_id < stride`.
    unsafe {
        let slot = (map as *const u16)
            .add(ent_idx * stride + comp_id)
            .read_unaligned();
        if slot == 0xffff {
            return None;
        }
        let pool_base = ((pools + (comp_id * 16) as u64) as *const u64).read_unaligned();
        let elem_size = ((pools + (comp_id * 16 + 8) as u64) as *const u64).read_unaligned();
        if !ptr_ok(pool_base) || !(1..=0x4_0000).contains(&elem_size) {
            return None;
        }
        let comp = pool_base.checked_add(u64::from(slot).checked_mul(elem_size)?)?;
        ptr_ok(comp).then_some((comp, elem_size))
    }
}

unsafe fn ecs_slot_ptr(
    ent_idx: usize,
    stride: usize,
    map: u64,
    pools: u64,
    comp_id: usize,
) -> Option<u64> {
    // SAFETY: forwarded to `ecs_slot_with_size`.
    unsafe { ecs_slot_with_size(ent_idx, stride, map, pools, comp_id) }.map(|(comp, _)| comp)
}

unsafe fn ped_comp(base: usize, ped_handle: u32, comp_id: usize) -> Option<u64> {
    if (ped_handle & 0x003e_0000) != 0x0006_0000 {
        return None;
    }
    // SAFETY: `.data` globals of build 1.0.2.1.
    unsafe {
        let stride = ((base + PED_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + PED_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + PED_COMP_POOLS) as *const u64).read_unaligned();
        ecs_slot_ptr(
            (ped_handle & INVALID_HANDLE_IDX) as usize,
            stride,
            map,
            pools,
            comp_id,
        )
    }
}

unsafe fn ped_from_pool_ref(base: usize, ped_ref: u32) -> Option<u64> {
    let idx = ped_ref & INVALID_HANDLE_IDX;
    if idx == INVALID_HANDLE_IDX {
        return None;
    }
    // SAFETY: ped pool `.data` global, pointer-checked.
    unsafe {
        let mut pool = ((base + PED_POOL) as *const u64).read_unaligned();
        if !ptr_ok(pool) {
            pool = ((base + ENTITY_POOL_PED) as *const u64).read_unaligned();
        }
        if !ptr_ok(pool) {
            return None;
        }
        let storage = (pool as *const u64).read_unaligned();
        let elem_size = u64::from(((pool + 0x08) as *const u32).read_unaligned());
        let flags_ptr = ((pool + 0x28) as *const u64).read_unaligned();
        let occ_mask = ((pool + 0x30) as *const u32).read_unaligned();
        if !ptr_ok(storage)
            || !ptr_ok(flags_ptr)
            || occ_mask == 0
            || !(1..=0x4_0000).contains(&elem_size)
        {
            return None;
        }
        let flag = ((flags_ptr + u64::from(idx) * 4) as *const u32).read_unaligned();
        if (flag & occ_mask) != occ_mask || (flag & 0x07fe_0000) != (ped_ref & 0xfffe_0000) {
            return None;
        }
        let ped = storage.checked_add(u64::from(idx).checked_mul(elem_size)?)?;
        (ptr_ok(ped) && ((ped + 0x30) as *const u8).read() == ENTITY_TYPE_PED).then_some(ped)
    }
}

unsafe fn vehicle_ped_is_in(base: usize, player: u64, ped_handle: u32) -> Option<u64> {
    // SAFETY: checked player ped and vehicle components.
    unsafe {
        if ((player + 0x30) as *const u8).read() != ENTITY_TYPE_PED {
            return None;
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEHICLE) {
            let flags = ((comp + 0x10) as *const u32).read_unaligned();
            let veh = ((comp + 0x898) as *const u64).read_unaligned();
            if flags & PED_IN_VEHICLE_BIT != 0
                && ptr_ok(veh)
                && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE
            {
                return Some(veh);
            }
        }
        if let Some(comp) = ped_comp(base, ped_handle, PED_COMP_VEH_ALT)
            && ((comp + 0xdb2) as *const u8).read() & 1 != 0
        {
            let veh = ((comp + 0xda0) as *const u64).read_unaligned();
            if ptr_ok(veh) && ((veh + 0x30) as *const u8).read() == ENTITY_TYPE_VEHICLE {
                return Some(veh);
            }
        }
        None
    }
}

unsafe fn veh_seat_comp(base: usize, veh_handle: u32) -> Option<u64> {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return None;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    let type_idx = ((veh_handle >> 17) & 0x1f) as usize;
    // SAFETY: component registry in `.data` (32 entries).
    unsafe {
        let reg = base + GLOBAL_COMP_REGISTRY + type_idx * GLOBAL_COMP_REG_STRIDE;
        let stride = ((reg + 0x14) as *const u32).read_unaligned() as usize;
        let comp_slot = ((reg + VEH_SEAT_COMP_SLOT_OFF) as *const u8).read() as usize;
        if comp_slot == 0xff {
            return None;
        }
        let map = ((reg + 0x20) as *const u64).read_unaligned();
        let pools = ((reg + 0x30) as *const u64).read_unaligned();
        ecs_slot_ptr(ent_idx, stride, map, pools, comp_slot)
    }
}

unsafe fn is_driver_of(base: usize, veh: u64, player: u64) -> bool {
    // SAFETY: vehicle seat manager (`seat_comp + 0x40`) and driver ped.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        let Some(seat_comp) = veh_seat_comp(base, veh_handle) else {
            return false;
        };
        let seat_mgr = seat_comp + 0x40;
        let driver_seat = (seat_mgr as *const u8).read() as usize;
        if driver_seat > 0x0f {
            return false;
        }
        let ped_ref =
            ((seat_mgr + 0x44 + (driver_seat * 4) as u64) as *const u32).read_unaligned();
        ped_from_pool_ref(base, ped_ref) == Some(player)
    }
}

fn classify_driver_seat(veh_type: Option<u32>) -> Seat {
    match veh_type {
        Some(t) if t <= 31 && (VEH_TYPE_AIRCRAFT_MASK >> t) & 1 != 0 => Seat::AircraftPilot,
        Some(t) if t <= 31 && (VEH_TYPE_BOAT_MASK >> t) & 1 != 0 => Seat::BoatDriver,
        _ => Seat::Driver,
    }
}

unsafe fn veh_has_tag(base: usize, veh_handle: u32, tag_hash: u32) -> bool {
    if (veh_handle & 0x003e_0000) != 0x0004_0000 {
        return false;
    }
    let ent_idx = (veh_handle & INVALID_HANDLE_IDX) as usize;
    // SAFETY: build 1.0.2.1 vehicle ECS component `0x0d` (`0x144db6340`) and tag
    // bitset lookup (`0x1401a2a90` / `0x1432ebd00`), pointer- and bounds-checked.
    unsafe {
        let stride = ((base + VEH_COMP_STRIDE) as *const u32).read_unaligned() as usize;
        let map = ((base + VEH_COMP_MAP) as *const u64).read_unaligned();
        let pools = ((base + VEH_COMP_POOLS) as *const u64).read_unaligned();
        let Some((comp, elem_size)) =
            ecs_slot_with_size(ent_idx, stride, map, pools, VEH_COMP_TAGS)
        else {
            return false;
        };
        let mgr = ((base + VEH_TAG_MGR) as *const u64).read_unaligned();
        if !ptr_ok(mgr) {
            return false;
        }
        let table = ((mgr + 0x10) as *const u64).read_unaligned();
        let limit = ((mgr + 0x3c) as *const i32).read_unaligned();
        if !ptr_ok(table) || limit <= 0 {
            return false;
        }
        let count = ((table + 0x14) as *const u32).read_unaligned();
        let hashes = ((table + 0x18) as *const u64).read_unaligned();
        if count == 0 || count > 8192 || !ptr_ok(hashes) {
            return false;
        }
        let max_bits = (limit as u32).min(4096);
        let Some(bit) = (0..count).find(|&i| {
            ((hashes + u64::from(i) * 4) as *const u32).read_unaligned() == tag_hash
        }) else {
            return false;
        };
        if bit >= max_bits {
            return false;
        }
        let word_off = VEH_TAGS_BITSET_OFF + u64::from(bit >> 5) * 4;
        if word_off.checked_add(4).is_none_or(|end| end > elem_size) {
            return false;
        }
        let word = ((comp + word_off) as *const u32).read_unaligned();
        (word >> (bit & 31)) & 1 != 0
    }
}

unsafe fn is_wheelchair_veh(base: usize, veh: u64) -> bool {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return false;
    }
    // SAFETY: pointer-checked `CVehicle`; `+0x9c` is its ECS handle.
    unsafe {
        let veh_handle = ((veh + 0x9c) as *const u32).read_unaligned();
        veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR)
    }
}

unsafe fn vehicle_model_type(veh: u64) -> Option<u32> {
    let veh = veh & !0x0f;
    if !ptr_ok(veh) {
        return None;
    }
    // SAFETY: pointer-checked `CVehicleModelInfo`.
    unsafe {
        let model_info = ((veh + 0x20) as *const u64).read_unaligned();
        if !ptr_ok(model_info)
            || ((model_info + 0x99) as *const u8).read() & MODEL_TYPE_MASK != MODEL_TYPE_VEHICLE
        {
            return None;
        }
        Some(((model_info + VEH_MODEL_TYPE_OFF) as *const u32).read_unaligned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_ne_bytes());
    }

    #[test]
    fn classify_driver_seat_separates_aircraft_boats_and_land_vehicles() {
        for air in [1, 5, 6] {
            assert_eq!(classify_driver_seat(Some(air)), Seat::AircraftPilot);
        }
        for boat in [9, 10, 11] {
            assert_eq!(classify_driver_seat(Some(boat)), Seat::BoatDriver);
        }
        for land in [0, 2, 7, 8, 12, 13] {
            assert_eq!(classify_driver_seat(Some(land)), Seat::Driver);
        }
        assert_eq!(classify_driver_seat(None), Seat::Driver);
        assert_eq!(classify_driver_seat(Some(99)), Seat::Driver);
    }

    #[test]
    fn auto_center_mode_delays_for_1_5s_and_cycles() {
        assert!(!should_bypass_auto_center_at(AutoCenterMode::On, 100, 200));
        assert!(should_bypass_auto_center_at(AutoCenterMode::Off, 0, 10_000_000));
        assert!(!should_bypass_auto_center_at(AutoCenterMode::Auto, 0, 500_000));
        assert!(should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_499_999
        ));
        assert!(!should_bypass_auto_center_at(
            AutoCenterMode::Auto,
            1_000_000,
            2_500_000
        ));
        AUTO_CENTER_MODE.store(AutoCenterMode::On as u8, Ordering::SeqCst);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Auto);
        assert_eq!(cycle_auto_center(), AutoCenterMode::Off);
        assert_eq!(cycle_auto_center(), AutoCenterMode::On);
    }

    #[test]
    fn auto_center_hold_resets_springs_and_preserves_internal_pointers() {
        let mut ac = vec![0u64; 0x40]; // 0x200 bytes, 8-byte aligned
        let mut out_vec = [9.0f32, 9.0, 9.0, 9.0];
        let ac_bytes = unsafe {
            std::slice::from_raw_parts_mut(ac.as_mut_ptr().cast::<u8>(), ac.len() * 8)
        };
        let out_ptr = out_vec.as_mut_ptr() as u64;
        write_u64(ac_bytes, 0xe8, out_ptr);
        // Sentinel pointers in the +0x138..+0x178 range (including +0x150 and +0x158)
        // must remain completely untouched so camFollowAutoCenter::Update never dereferences null.
        let sentinel_150 = 0x0000_0267_3bef_0150u64;
        let sentinel_158 = 0x0000_0267_3bef_0158u64;
        write_u64(ac_bytes, 0x150, sentinel_150);
        write_u64(ac_bytes, 0x158, sentinel_158);
        ac_bytes[0x178..0x17c].copy_from_slice(&42.0f32.to_ne_bytes());
        ac_bytes[0x17c..0x180].copy_from_slice(&7.0f32.to_ne_bytes());

        unsafe { hold_auto_center(ac.as_mut_ptr() as u64, 1.25, -0.35) };

        assert_eq!(out_vec, [1.25, -0.35, 0.0, 0.0]);
        let read_f32 = |off: usize| f32::from_ne_bytes(ac_bytes[off..off + 4].try_into().unwrap());
        let read_u64 = |off: usize| u64::from_ne_bytes(ac_bytes[off..off + 8].try_into().unwrap());
        assert_eq!(read_f32(0xf0), 1.25);
        assert_eq!(read_f32(0xf4), -0.35);
        assert_eq!(read_f32(0x80), 1.25);
        assert_eq!(read_f32(0x9c), -0.35);
        assert_eq!(read_f32(0x178), 0.0);
        assert_eq!(read_f32(0x17c), 7.0, "+0x17c must stay untouched");
        assert_eq!(read_u64(0x150), sentinel_150, "+0x150 internal pointer must stay untouched");
        assert_eq!(read_u64(0x158), sentinel_158, "+0x158 internal pointer must stay untouched");
    }

    #[test]
    fn cinematic_camera_active_matches_dominant_director_pointer() {
        let mut arena = vec![0u8; CAM_GAMEPLAY_DIRECTOR + 16];
        let base = arena.as_ptr() as usize;
        let mut cin_a = vec![0u64; 0x60];
        let mut cin_b = vec![0u64; 0x60];
        let gameplay = vec![0u64; 0x60];
        let other = vec![0u64; 0x60];
        let set_rs = |dir: &mut Vec<u64>, val: u32| {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(dir.as_mut_ptr().cast::<u8>(), dir.len() * 8)
            };
            write_u32(bytes, CAM_DIR_RENDER_STATE_OFF as usize, val);
        };
        set_rs(&mut cin_a, 3);
        set_rs(&mut cin_b, 3);
        let cin_a_ptr = cin_a.as_ptr() as u64;
        let cin_b_ptr = cin_b.as_ptr() as u64;
        let game_ptr = gameplay.as_ptr() as u64;
        let other_ptr = other.as_ptr() as u64;
        unsafe {
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_GAMEPLAY_DIRECTOR, game_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_DIRECTOR, cin_a_ptr);
            write_u64(&mut arena, CAM_CINEMATIC_ALT_DIRECTOR, cin_b_ptr);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            assert!(!cinematic_camera_active_in(base).0);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_a_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1470"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, cin_b_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, game_ptr);
            set_rs(&mut cin_b, 1);
            assert_eq!(cinematic_camera_active_in(base), (true, "cinematic_1478"));
            set_rs(&mut cin_b, 3);
            write_u64(&mut arena, CAM_DOMINANT_DIRECTOR, other_ptr);
            assert_eq!(cinematic_camera_active_in(base), (true, "non_gameplay"));
        }
    }

    #[test]
    fn wheelchair_tag_matches_engine_bitset_layout_and_bounds() {
        let mut arena = vec![0u8; VEH_COMP_POOLS + 16];
        let base = arena.as_ptr() as usize;
        let stride = 0x10usize;
        let ent_idx = 3usize;
        let slot = 2u16;
        let elem_size = 0x700u64;

        let mut comp_map = vec![0xffffu16; (ent_idx + 1) * stride];
        comp_map[ent_idx * stride + VEH_COMP_TAGS] = slot;

        let mut pool_buf = vec![0u64; ((slot as usize + 1) * elem_size as usize) / 8];
        let mut pools = vec![0u64; stride * 2];
        pools[VEH_COMP_TAGS * 2] = pool_buf.as_ptr() as u64;
        pools[VEH_COMP_TAGS * 2 + 1] = elem_size;

        let mut hashes = vec![0x1111_1111u32; 40];
        hashes[37] = VEH_TAG_WHEELCHAIR; // word 1, bit 5

        let mut table = vec![0u64; 8];
        let table_bytes = unsafe {
            std::slice::from_raw_parts_mut(table.as_mut_ptr().cast::<u8>(), table.len() * 8)
        };
        write_u32(table_bytes, 0x14, hashes.len() as u32);
        write_u64(table_bytes, 0x18, hashes.as_ptr() as u64);

        let mut mgr = vec![0u64; 10];
        let mgr_bytes = unsafe {
            std::slice::from_raw_parts_mut(mgr.as_mut_ptr().cast::<u8>(), mgr.len() * 8)
        };
        write_u64(mgr_bytes, 0x10, table.as_ptr() as u64);
        write_u32(mgr_bytes, 0x3c, 64);

        write_u32(&mut arena, VEH_COMP_STRIDE, stride as u32);
        write_u64(&mut arena, VEH_COMP_MAP, comp_map.as_ptr() as u64);
        write_u64(&mut arena, VEH_COMP_POOLS, pools.as_ptr() as u64);
        write_u64(&mut arena, VEH_TAG_MGR, mgr.as_ptr() as u64);

        let veh_handle = 0x0004_0000u32 | ent_idx as u32;
        let ped_handle = 0x0006_0000u32 | ent_idx as u32;
        let comp_off = (slot as usize) * (elem_size as usize);
        let word_off = comp_off + VEH_TAGS_BITSET_OFF as usize + (37 >> 5) * 4;

        unsafe {
            // Bit clear -> not a wheelchair.
            assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
            assert!(!veh_has_tag(base, ped_handle, VEH_TAG_WHEELCHAIR));

            // Set bit 37 (word 1, bit 5) -> detected as wheelchair.
            let pool_bytes = std::slice::from_raw_parts_mut(
                pool_buf.as_mut_ptr().cast::<u8>(),
                pool_buf.len() * 8,
            );
            write_u32(pool_bytes, word_off, 1u32 << (37 & 31));
            assert!(veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));

            // Bit index past manager limit -> rejected.
            write_u32(mgr_bytes, 0x3c, 37);
            assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
            write_u32(mgr_bytes, 0x3c, 64);
            assert!(veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));

            // Bitset word past component elem_size -> safely rejected without OOB read.
            pools[VEH_COMP_TAGS * 2 + 1] = VEH_TAGS_BITSET_OFF + 4;
            assert!(!veh_has_tag(base, veh_handle, VEH_TAG_WHEELCHAIR));
        }
    }
}
