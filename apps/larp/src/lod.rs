//! Draw distances the layer changes as the title starts: the `tree_fix` option and the
//! distance multipliers of the untested page (`larp_game::settings::Lod`). Game build
//! 1.0.2.1; every site's first bytes are compared before it is detoured, and a build whose
//! bytes differ is left alone.
//!
//! `tree_fix`. Instanced vegetation (trees, bushes, grass clumps, rocks, clutter) is drawn by
//! entity batches, and each batch takes its distances from its own map definition, not from
//! its model's `lodDist` or the world LOD scale. The batch init (`CEntityBatch` vtable +0x30,
//! title+0x5290580, `(batch, def, archetype, flags, 0)`) converts def+0x60 (the batch's LOD
//! distance, a u16 at batch+0x88) and def+0x168 (its instances' draw distance, 200 m on a
//! live tree batch, an i32 at batch+0xE8). Past that distance the title draws a flat
//! stand-in, and the hand-off is the "transparent, then solid" fade seen while driving up to
//! a tree. The init is detoured and both values are multiplied by the option's value
//! (150% to 400%) before it runs.
//!
//! The untested multipliers: `tree_model_distance` scales the `lodDist` of the tree, palm
//! and bush archetypes of `levels/americas/vegetation` as
//! `fwArchetype::InitArchetypeFromDefinition` (title+0x517ddc0) fills them in. The others
//! scale `visualsettings.dat` values by name, through the getter the title reads them with
//! (`float visualsettings_get(u32 joaat(name), float default)`, title+0x501aca0), most of
//! them once at start.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::settings::{Lod, Target};

#[path = "lod_hashes.rs"]
mod hashes;


const BATCH_INIT: usize = 0x529_0580;
/// `push r15; push r14; push r13; push r12; push rsi; push rdi; push rbp; push rbx; sub rsp, 38h`:
/// the four two-byte pushes are displaced.
const BATCH_HEAD: [u8; 16] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38];
const BATCH_DISPLACED: usize = 8;
const DEF_LOD: usize = 0x60;
const DEF_INSTANCES: usize = 0x168;

const ARCHETYPE_INIT: usize = 0x517_ddc0;
/// `push rsi; push rdi; push rbx; sub rsp, 30h; mov rax, [rcx]`: the first seven bytes are displaced.
const ARCHETYPE_HEAD: [u8; 10] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8b, 0x01];
const ARCHETYPE_DISPLACED: usize = 7;
const ARCHETYPE_LOD_DIST: usize = 0x3c;
const ARCHETYPE_NAME: usize = 0x68;

const GET: usize = 0x501_aca0;
/// `push rsi; sub rsp, 30h; mov esi, ecx; vmovss [rsp+2Ch], xmm1`: the first five bytes are displaced.
const GET_HEAD: [u8; 13] = [0x56, 0x48, 0x83, 0xec, 0x30, 0x89, 0xce, 0xc5, 0xfa, 0x11, 0x4c, 0x24, 0x2c];
const GET_DISPLACED: usize = 5;

/// The `visualsettings.dat` names each multiplier scales.
const fn names(which: Lod) -> &'static [&'static str] {
    match which {
        Lod::TreeModels => &[],
        Lod::Vehicles => &["car.lod.distance.high", "car.lod.distance.low"],
        Lod::Peds => &[
            "ped.lod.distance.high",
            "ped.lod.distance.medium",
            "ped.lod.distance.low",
            "pedincar.lod.distance.high",
        ],
        Lod::LodLights => &["lodlight.small.range", "lodlight.medium.range", "lodlight.large.range"],
        Lod::TreeImposterDistance => &["imposter.trees.imposterDistScale", "imposter.trees.SLODDistanceScale"],
        Lod::TreeImposterFade => &["imposter.trees.fadelength", "imposter.trees.SLODFadeLength"],
    }
}

const SETTINGS_LODS: [Lod; 5] = [Lod::Vehicles, Lod::Peds, Lod::LodLights, Lod::TreeImposterDistance, Lod::TreeImposterFade];

/// The title's name hash (lower-cased one-at-a-time).
const fn joaat(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < b.len() {
        h = h.wrapping_add(b[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

static BATCH_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TREE_FIX_SCALE: AtomicU32 = AtomicU32::new(0x3f80_0000);
static BATCHES: AtomicU64 = AtomicU64::new(0);
/// Definitions already scaled, with the distance they were left at: a batch made again from
/// the same definition is not scaled twice; a definition loaded again at the same address
/// (its distance the title's again) is.
static DONE: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);

static ARCHETYPE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static TREE_MODEL_SCALE: AtomicU32 = AtomicU32::new(0x3f80_0000);
static ARCHETYPES: AtomicU64 = AtomicU64::new(0);

static GET_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// `hash -> (multiplier, name)`.
static GET_TABLE: OnceLock<HashMap<u32, (f32, &'static str)>> = OnceLock::new();
static GET_LOGGED: Mutex<Option<std::collections::HashSet<u32>>> = Mutex::new(None);

extern "system" fn batch_init(batch: usize, def: usize, archetype: usize, flags: u32, extra: usize) -> u64 {
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, usize, u32, usize) -> u64 =
        unsafe { std::mem::transmute(BATCH_ORIGINAL.load(Ordering::Acquire)) };
    if def != 0 {
        // SAFETY: the definition the title passes; read and written as the init reads it.
        unsafe { scale_batch_def(def) };
    }
    original(batch, def, archetype, flags, extra)
}

/// # Safety
/// `def` is a batch definition the title passes to the batch init.
unsafe fn scale_batch_def(def: usize) {
    // SAFETY: by contract.
    unsafe {
        let lod_at = (def + DEF_LOD) as *mut f32;
        let lod = std::ptr::read(lod_at);
        if !(lod.is_finite() && lod > 0.0) {
            return;
        }
        let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        let map = done.get_or_insert_with(HashMap::new);
        if map.get(&def) == Some(&lod.to_bits()) {
            return;
        }
        let scale = f32::from_bits(TREE_FIX_SCALE.load(Ordering::Relaxed));
        // The batch keeps its distance as a u16.
        let new_lod = (lod * scale).min(65000.0);
        std::ptr::write(lod_at, new_lod);
        let at = (def + DEF_INSTANCES) as *mut f32;
        let instances = std::ptr::read(at);
        if instances.is_finite() && instances > 0.0 {
            std::ptr::write(at, (instances * scale).min(65000.0));
        }
        map.insert(def, new_lod.to_bits());
        drop(done);
        let n = BATCHES.fetch_add(1, Ordering::Relaxed);
        if n < 3 || (n + 1).is_power_of_two() {
            tracing::info!(
                "lod: tree_fix: {} batches scaled (latest: lod {lod} -> {new_lod} m, instances {instances} -> {} m)",
                n + 1,
                instances * scale
            );
        }
    }
}

fn is_vegetation(hash: u32) -> bool {
    hashes::TREES.binary_search(&hash).is_ok() || hashes::BUSHES.binary_search(&hash).is_ok()
}

extern "system" fn archetype_init(archetype: usize, def: usize, flag: u32) -> u64 {
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(ARCHETYPE_ORIGINAL.load(Ordering::Acquire)) };
    let result = original(archetype, def, flag);
    // SAFETY: the archetype the function has just filled in.
    unsafe {
        let hash = std::ptr::read((archetype + ARCHETYPE_NAME) as *const u32);
        if is_vegetation(hash) {
            let at = (archetype + ARCHETYPE_LOD_DIST) as *mut f32;
            let d = std::ptr::read(at);
            if d.is_finite() && d > 0.0 {
                let scaled = d * f32::from_bits(TREE_MODEL_SCALE.load(Ordering::Relaxed));
                std::ptr::write(at, scaled);
                let n = ARCHETYPES.fetch_add(1, Ordering::Relaxed);
                if n < 3 || (n + 1).is_power_of_two() {
                    tracing::info!("lod: tree_model_distance: {} models scaled (latest {hash:#010x}: {d} -> {scaled} m)", n + 1);
                }
            }
        }
    }
    result
}

extern "system" fn get(hash: u32, default: f32) -> f32 {
    // SAFETY: the getter as it was, with its own arguments.
    let original: extern "system" fn(u32, f32) -> f32 = unsafe { std::mem::transmute(GET_ORIGINAL.load(Ordering::Acquire)) };
    let value = original(hash, default);
    let Some(&(scale, name)) = GET_TABLE.get().and_then(|t| t.get(&hash)) else { return value };
    let scaled = value * scale;
    let mut logged = GET_LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if logged.get_or_insert_with(Default::default).insert(hash) {
        tracing::info!("lod: {name} {value} -> {scaled}");
    }
    scaled
}

/// The multiplier this run gives an option; `None` at 100% or default.
fn scale_of(target: Target) -> Option<f32> {
    let v = larp_hle::settings::start_value(target)? as f32;
    (v.is_finite() && v > 0.0 && (v - 1.0).abs() > 1e-4).then_some(v)
}

/// Whether the image at `base` has `head` at `rva`.
fn has(base: usize, rva: usize, head: &[u8]) -> bool {
    // SAFETY: inside the mapped image; read before anything is written.
    unsafe { std::slice::from_raw_parts((base + rva) as *const u8, head.len()) == head }
}

/// Detours what this run's options ask for in the image at `base`. Call before the title runs.
pub fn install(base: usize) {
    if let Some(scale) = scale_of(Target::TreeFix) {
        TREE_FIX_SCALE.store(scale.to_bits(), Ordering::Relaxed);
        if !has(base, BATCH_INIT, &BATCH_HEAD) {
            tracing::warn!("lod: the batch init is not at title+{BATCH_INIT:#x} in this build; tree_fix does nothing");
        } else {
            // SAFETY: the function's head (compared above; four whole push instructions, no
            // branch or RIP-relative operand); the hook has its signature; no title code runs yet.
            match unsafe {
                larp_loader::detour(base + BATCH_INIT, &BATCH_HEAD[..BATCH_DISPLACED], &[], batch_init as *const () as usize, &BATCH_ORIGINAL)
            } {
                Ok(()) => tracing::info!("lod: tree_fix: batch init at title+{BATCH_INIT:#x} detoured; batch distances x{scale}"),
                Err(e) => tracing::warn!("lod: tree_fix: batch init at title+{BATCH_INIT:#x} not detoured: {e}"),
            }
        }
    }

    if let Some(scale) = scale_of(Target::Lod(Lod::TreeModels)) {
        if !has(base, ARCHETYPE_INIT, &ARCHETYPE_HEAD) {
            tracing::warn!("lod: the archetype init is not at title+{ARCHETYPE_INIT:#x} in this build; tree_model_distance does nothing");
        } else {
            TREE_MODEL_SCALE.store(scale.to_bits(), Ordering::Relaxed);
            // SAFETY: the function's head (compared above; whole instructions, no branch or
            // RIP-relative operand among the seven displaced); the hook has its signature; no
            // title code runs yet.
            match unsafe {
                larp_loader::detour(
                    base + ARCHETYPE_INIT,
                    &ARCHETYPE_HEAD[..ARCHETYPE_DISPLACED],
                    &[],
                    archetype_init as *const () as usize,
                    &ARCHETYPE_ORIGINAL,
                )
            } {
                Ok(()) => tracing::info!(
                    "lod: tree_model_distance: archetype init at title+{ARCHETYPE_INIT:#x} detoured; {} tree and {} bush models x{scale}",
                    hashes::TREES.len(),
                    hashes::BUSHES.len()
                ),
                Err(e) => tracing::warn!("lod: tree_model_distance: archetype init at title+{ARCHETYPE_INIT:#x} not detoured: {e}"),
            }
        }
    }

    let mut table = HashMap::new();
    for which in SETTINGS_LODS {
        if let Some(scale) = scale_of(Target::Lod(which)) {
            for name in names(which) {
                table.insert(joaat(name), (scale, *name));
            }
        }
    }
    if table.is_empty() {
        return;
    }
    if !has(base, GET, &GET_HEAD) {
        tracing::warn!("lod: the visualsettings getter is not at title+{GET:#x} in this build; the distance multipliers do nothing");
        return;
    }
    let n = table.len();
    let _ = GET_TABLE.set(table);
    // SAFETY: the getter's head (compared above; whole instructions, no branch or RIP-relative
    // operand among the five displaced); the hook has its signature; no title code runs yet.
    match unsafe { larp_loader::detour(base + GET, &GET_HEAD[..GET_DISPLACED], &[], get as *const () as usize, &GET_ORIGINAL) } {
        Ok(()) => tracing::info!("lod: visualsettings getter at title+{GET:#x} detoured; {n} values scaled"),
        Err(e) => tracing::warn!("lod: visualsettings getter at title+{GET:#x} not detoured: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_sorted_and_hold_the_oak() {
        assert!(hashes::TREES.windows(2).all(|w| w[0] < w[1]));
        assert!(hashes::BUSHES.windows(2).all(|w| w[0] < w[1]));
        // An oak found in memory with lodDist 600.
        assert!(is_vegetation(0x02CE_87AA));
    }

    #[test]
    fn hash_matches_the_title() {
        // `mov ecx, 0x43253e9a` before the getter call for this name.
        assert_eq!(joaat("imposter.trees.SLODDistanceScale"), 0x4325_3E9A);
    }
}
