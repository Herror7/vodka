//! Hooks in the title's own code, placed before it runs: the table for
//! the build is `larp_game::hooks`, the detours are the loader's, and
//! what a hook learns goes to the graphics side.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

static FENCE_WAIT_ORIG: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FAST_HITS: AtomicU64 = AtomicU64::new(0);
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static WAKE_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUT_HITS: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);

fn opt_fence_wait_enabled() -> bool {
    match std::env::var("LARP_OPT_FENCE_WAIT").ok().as_deref().map(str::trim) {
        Some("0" | "off" | "false" | "no" | "OFF" | "FALSE" | "NO") => false,
        _ => true,
    }
}

/// Installs the native WaitOnAddress fence wait on the supported retail build
/// unless disabled via `LARP_OPT_FENCE_WAIT=0` (`larpcity/larp#4477`).
pub fn fence_wait(blake3_hex: &str, base: usize) {
    // The title's recursive locks also wait when GPU fence detours are off.
    watchdog_lock::install(blake3_hex, base);
    // Cache the switch before title threads run, even with the detour off.
    #[cfg(feature = "diagnostics")]
    larp_gpu::fence::waits::enabled();
    if !opt_fence_wait_enabled() {
        return;
    }
    let Some(hook) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.fence_wait) else {
        tracing::debug!("hook: fence wait is unavailable for this build");
        return;
    };
    DEFAULT_COMPARE.store(base + hook.default_compare, Ordering::Relaxed);
    let f = hook.wait;
    // SAFETY: this build's entry and signature are known, and the title
    // has not started yet.
    match unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            fence_wait_detour as *const () as usize,
            &FENCE_WAIT_ORIG,
        )
    } {
        Ok(()) => tracing::info!("hook: installed title fence wait (WaitOnAddress)"),
        Err(error) => tracing::warn!(%error, "hook: could not install title fence wait"),
    }
}

/// #1889: the worker at +0x27efac enters the title's recursive lock. Its
/// contended path at +0xa7c3ee loops immediately when +0x6180 cannot retain
/// a semaphore slot. A failed compare normally updates the caller's snapshot
/// and the loop makes progress. An unchanged, unavailable slot can burn a
/// whole processor until the watchdog fires. Back off only in that case.
/// This cannot repair a stale object or replace a missing unlock.
mod watchdog_lock {
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
    const CALL: usize = 0xA7_C3EE;
    const WAIT: usize = 0x6180;
    const ORIGINAL: [u8; 5] = [0xE8, 0x8D, 0x9D, 0x58, 0xFF];
    type Wait = unsafe extern "system" fn(usize, u32, *mut u64) -> u8;
    static WAIT_FN: OnceLock<Wait> = OnceLock::new();

    pub(super) fn install(hash: &str, base: usize) {
        if !std::env::var("LARP_TITLE_WATCHDOG").is_ok_and(|s| s.trim() == "lock-retry") {
            return;
        }
        if !BUILD.eq_ignore_ascii_case(hash) {
            tracing::warn!("hook: lock retry unavailable for this build");
            return;
        }
        // SAFETY: this exact image is mapped before title execution. The
        // caller passes the semaphore, a count of one and a stack snapshot.
        let original = unsafe { std::mem::transmute::<usize, Wait>(base + WAIT) };
        if WAIT_FN.set(original).is_err() {
            return;
        }
        // SAFETY: the loader verifies the direct call and its destination.
        // No other call to the semaphore helper is redirected.
        match unsafe { larp_loader::call_site(base + CALL, &ORIGINAL, wait as *const () as usize) } {
            Ok(()) => tracing::info!("hook: recursive lock retry backoff enabled"),
            Err(error) => tracing::warn!(%error, "hook: lock retry not installed"),
        }
    }

    const LIMIT: u32 = 1024;

    #[derive(Clone, Copy, Default)]
    struct Retries {
        semaphore: usize,
        snapshot: u64,
        repeats: u32,
    }

    impl Retries {
        fn pause(&mut self, semaphore: usize, before: u64, after: u64, result: u8) -> bool {
            // The low seven bits are the slot, 127 requests a new one.
            if result != 0 || before != after || after & 127 == 127 {
                self.repeats = 0;
                return false;
            }
            if self.semaphore != semaphore || self.snapshot != after {
                *self = Self { semaphore, snapshot: after, repeats: 0 };
            }
            self.repeats += 1;
            if self.repeats < LIMIT {
                return false;
            }
            self.repeats = 0;
            true
        }
    }

    unsafe extern "system" fn wait(semaphore: usize, count: u32, snapshot: *mut u64) -> u8 {
        thread_local! { static RETRIES: Cell<Retries> = Cell::default(); }
        let original = WAIT_FN.get().expect("published before the call site");
        // SAFETY: the snapshot belongs to this caller's stack. Only the
        // original function reads or modifies the shared semaphore.
        let (before, result, after) = unsafe {
            let before = snapshot.read();
            let result = original(semaphore, count, snapshot);
            (before, result, snapshot.read())
        };
        let mut retries = RETRIES.get();
        let pause = retries.pause(semaphore, before, after, result);
        RETRIES.set(retries);
        if pause {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    slot = after & 127,
                    balance = (after as i64) >> 32,
                    "watchdog: recursive lock retried {LIMIT} times with unchanged semaphore"
                );
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        result
    }

    #[test]
    fn wrapper_forwards_the_count_result_and_changed_snapshot() {
        let rel = i32::from_le_bytes(ORIGINAL[1..].try_into().unwrap());
        assert_eq!((CALL + 5).wrapping_add_signed(rel as isize), WAIT);
        unsafe extern "system" fn mock(semaphore: usize, count: u32, word: *mut u64) -> u8 {
            // SAFETY: the test gives us a writable stack word.
            unsafe { word.write(semaphore as u64) };
            count as u8
        }
        assert!(WAIT_FN.set(mock).is_ok());
        let mut word = 7;
        // SAFETY: the mock accepts these arguments and lives through the test.
        assert_eq!(unsafe { wait(42, 1, &mut word) }, 1);
        assert_eq!(word, 42);
    }

    #[test]
    fn retries_only_back_off_on_the_same_failed_wait_without_progress() {
        let mut retries = Retries::default();
        for _ in 1..LIMIT {
            assert!(!retries.pause(10, 3, 3, 0));
        }
        assert!(retries.pause(10, 3, 3, 0));
        for (addr, before, after, result) in [
            (20, 3, 3, 0), (10, 4, 4, 0), (10, 3, 5, 0), (10, 3, 3, 1), (10, 127, 127, 0),
        ] {
            retries = Retries::default();
            for _ in 1..LIMIT {
                assert!(!retries.pause(10, 3, 3, 0));
            }
            assert!(!retries.pause(addr, before, after, result));
            assert!(!retries.pause(10, 3, 3, 0));
        }
    }
}

/// Detours the title's spatial audio endpoint initializer
/// (`larp_game::hooks::SpatialAudioInit`) to diagnose COM failures on the
/// default endpoint and fall back to a working spatial render endpoint.
/// Call before the title runs. Ported from larpcity/larp v1.3.0 (#3179).
pub fn spatial_audio_init(blake3_hex: &str, base: usize) {
    let Some(spec) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.spatial_audio_init.as_ref()) else {
        tracing::debug!("hook: none for this build (spatial audio fallback)");
        return;
    };
    // SAFETY: `spec` is looked up by this image's BLAKE3 hash and no title
    // thread runs yet.
    match unsafe { larp_hle::spatial_fallback::install(base, spec) } {
        Ok(()) => tracing::info!(
            "hook: spatial audio initializer at title+{:#x} hooked for COM diagnostics and endpoint fallback",
            spec.init.rva
        ),
        Err(e) => tracing::warn!(
            "hook: spatial audio initializer at title+{:#x} not hooked: {e}",
            spec.init.rva
        ),
    }
}

/// Release the stream manager's lock even when the mixer has no output.
/// This leaves endpoint selection and the nonzero-output path unchanged.
///
/// # Safety
/// `base` must map the image identified by `blake3_hex` before the title runs.
pub unsafe fn audio_mix_unlock(blake3_hex: &str, base: usize) {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.audio_mix_unlock) else {
        tracing::debug!("hook: none for this build (audio mix unlock)");
        return;
    };
    // SAFETY: the caller supplies the idle image for this table. The loader
    // checks the original branch bytes before changing its displacement.
    match unsafe { larp_loader::patch(base + p.rva, p.old, p.new) } {
        Ok(()) => tracing::info!("hook: audio mix unlocks when it has no output (title+{:#x})", p.rva),
        Err(e) => tracing::warn!("hook: audio mix unlock at title+{:#x} not patched: {e}", p.rva),
    }
}

#[repr(C)]
struct FenceDesc {
    context: usize,
    compare: usize,
}

/// Safety-net `WaitOnAddress` timeout in `fence_wait_detour` (LarpCity #5602).
/// `fence::set()` wakes waiters immediately via `WakeByAddressAll`, so 25 ms
/// avoids 1 ms OS timer wakeups on every 16–35 ms GPU-bound frame.
const FENCE_WAIT_TIMEOUT_MS: u32 = 25;

fn fence_reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

extern "system" fn fence_wait_detour(obj: *const c_void, expected: u64, desc: *const FenceDesc, mode: u8) {
    let fallback = || {
        FALLBACKS.fetch_add(1, Ordering::Relaxed);
        type Original = extern "system" fn(*const c_void, u64, *const FenceDesc, u8);
        // SAFETY: the installed detour saved the original with this ABI.
        let original: Original = unsafe { std::mem::transmute(FENCE_WAIT_ORIG.load(Ordering::Acquire)) };
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title passes a live descriptor for this call.
    let desc = unsafe { &*desc };
    if desc.context != 0 || desc.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    type Address = extern "system" fn(*const c_void) -> u64;
    // SAFETY: the title's live fence object has an address method at slot 12.
    let get_address: Address = unsafe {
        let vtable = *obj.cast::<*const usize>();
        std::mem::transmute(*vtable.add(0x60 / size_of::<usize>()))
    };
    let addr = get_address(obj);
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence owns this aligned qword throughout the call.
    let value = unsafe { &*(addr as *const AtomicU64) };
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return fallback();
    }
    if fence_reached(observed, expected) {
        FAST_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    for _ in 0..64 {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return fallback();
        }
        if fence_reached(observed, expected) {
            SPIN_HITS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    // One sample across wakes and retries, excluding spins and the original call.
    #[cfg(feature = "diagnostics")]
    let finish_wait = larp_gpu::fence::waits::start_title();
    loop {
        // SAFETY: `addr` is an aligned live fence qword and `observed` is a local u64.
        let woken = unsafe {
            larp_hle::wait_on_address(addr as *const c_void, (&raw const observed).cast(), 8, FENCE_WAIT_TIMEOUT_MS)
        };
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            #[cfg(feature = "diagnostics")]
            finish_wait();
            return fallback();
        }
        if fence_reached(observed, expected) {
            #[cfg(feature = "diagnostics")]
            finish_wait();
            let hit = if woken { &WAKE_HITS } else { &TIMEOUT_HITS };
            let hits = hit.fetch_add(1, Ordering::Relaxed) + 1;
            if hits == 1 || (hits >= 64 && hits.is_power_of_two()) || hits % 4096 == 0 {
                tracing::info!(
                    fast_hits = FAST_HITS.load(Ordering::Relaxed),
                    spin_hits = SPIN_HITS.load(Ordering::Relaxed),
                    wake_hits = WAKE_HITS.load(Ordering::Relaxed),
                    timeout_hits = TIMEOUT_HITS.load(Ordering::Relaxed),
                    timeouts = TIMEOUTS.load(Ordering::Relaxed),
                    fallbacks = FALLBACKS.load(Ordering::Relaxed),
                    "hook: title fence wait counters"
                );
            }
            return;
        }
        if !woken {
            TIMEOUTS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Patches the title's constant buffer uploads in the image at `base` to
/// allocate on 256 bytes of the transient pool, if it is a build we have
/// them for (`larp_game::hooks::Hooks::constant_alignments`): a table's
/// constant view in the fed graphics heap is then on 256 bytes of its card
/// buffer, and bound where it is with no copy where no heap view reads it
/// (`larp_gpu`'s `draw::table_constants`). Without them such a view is
/// copied into the list's scratch memory there, as any view off 256 bytes
/// is. Call before the title runs.
pub fn constant_uploads(blake3_hex: &str, base: usize) {
    let Some(hooks) = larp_game::hooks::hooks(blake3_hex).filter(|h| !h.constant_alignments.is_empty()) else {
        tracing::warn!("hook: none for this build (constant buffer uploads): tables' constant views are copied");
        return;
    };
    let placed = hooks
        .constant_alignments
        .iter()
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet; `mov r8d, 10h` becomes
        // `mov r8d, 100h`.
        .filter(|&&rva| match unsafe {
            larp_loader::patch(base + rva, &[0x41, 0xB8, 0x10, 0, 0, 0], &[0x41, 0xB8, 0, 1, 0, 0])
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: constant alignment at title+{rva:#x} not patched: {e}");
                false
            }
        })
        .count();
    tracing::debug!(
        "hook: {placed} of {} constant buffer uploads allocate on 256 bytes of the transient pool (bound in place)",
        hooks.constant_alignments.len()
    );
}

/// The write-combined heap's size given to the title in place of the
/// console's: the most its allocator's u32 offsets hold, on the heap's
/// 2 MiB pages.
const WC_HEAP: u64 = 0xF000_0000;
/// The alias pool's pages given to the title in place of the console's
/// (2 GiB): the title turns the count into bytes in 32 bits.
const ALIAS_PAGES: u32 = 0x8000;

/// `xmem_extheap_alloc_vfn` and `xmem_extheap_free_vfn` as they were.
static WC_HEAP_ALLOC: AtomicUsize = AtomicUsize::new(0);
static WC_HEAP_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_extheap_alloc_vfn(allocator, size, align)`: the
/// function as it was, then the pages of what it handed out are committed
/// if the allocator is the write-combined heap's (`larp_gpu::wcdemand`).
extern "system" fn wc_heap_alloc(allocator: u64, size: u64, align: u64) -> u64 {
    // SAFETY: the function as it was, with its arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_ALLOC.load(Ordering::Acquire)) };
    let at = original(allocator, size, align);
    larp_hle::wcdemand::allocated(allocator as usize, at as usize, size as usize);
    at
}

/// In place of `xmem_extheap_free_vfn(allocator, address)`: the pages only
/// this allocation holds are given back, then the function as it was.
extern "system" fn wc_heap_free(allocator: u64, at: u64) -> u64 {
    larp_hle::wcdemand::freeing(allocator as usize, at as usize);
    // SAFETY: the function as it was, with its arguments; its `rax` is passed back.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(WC_HEAP_FREE.load(Ordering::Acquire)) };
    original(allocator, at)
}

/// Gives the title's write-combined heap and its alias pool room past the
/// console's (`larp_game::hooks::Capacities`), in the image at `base`,
/// if it is a build we have them for. Both are sized for the console's
/// memory, by the model the title sees, and the title stops at a break
/// when its render targets do not fit: at the render sizes and quality
/// options this host is given they do not (the pool's placer wanted 811
/// and 1293 MiB of its 710; the heap had no range for a target of the
/// output's size). Here neither size is memory: the heap is a reservation
/// committed as the title allocates from it (`larp_gpu::wcdemand`), and
/// the pool's pages are a section never committed, its targets and buffers
/// on the card only (`larp_gpu::regions`).
///
/// The pool's page numbers lie in a table in the image with room for 1 GiB
/// of pages, so the table moves to memory of ours near the image and the
/// four instructions that address it are aimed there; without that the
/// pool keeps the console's size. Call before the title runs.
pub fn capacities(blake3_hex: &str, base: usize) {
    let Some(c) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.capacities.as_ref()) else {
        tracing::warn!("hook: none for this build (capacities): the write-combined heap and the alias pool are the console's");
        return;
    };
    larp_hle::title_wc_heap(base + c.wc_heap_allocator);
    install_wc_demand(c, base);
    let target = crate::mods::ultrawide_target();
    // Native and oversized ini runs can write these same capacity sites.
    // Settle those before touching any site. A rejected patch falls back
    // to the ordinary title path, a successful one owns all three pools.
    if target.is_some_and(|t| !t.hosted) && larp_ultrawide::settle() {
        tracing::info!("hook: VI-Ultrawide owns the render pools and back-buffer budget");
        return;
    }
    let enlarged = enlarge_render_pools(c, base);
    backbuffer_budget(c, base, enlarged, target.filter(|t| t.hosted));
}

fn install_wc_demand(c: &larp_game::hooks::Capacities, base: usize) {
    // The heap committed as it is used: both entries hooked, or the heap
    // stays the title's own commit (at the size patched below).
    let entries = [
        ("xmem_extheap_alloc_vfn", c.wc_heap_alloc, wc_heap_alloc as *const () as usize, &WC_HEAP_ALLOC),
        ("xmem_extheap_free_vfn", c.wc_heap_free, wc_heap_free as *const () as usize, &WC_HEAP_FREE),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = entries
        .iter()
        .find(|(_, f, ..)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    match differs {
        Some((name, f, ..)) => tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva),
        None => {
            // SAFETY: the table is for this exact image (its hash), mapped at `base`, its
            // entries compared above, and no title code runs yet. The alloc's detour goes
            // first: alone it commits pages that are committed already.
            let placed = entries.iter().all(|&(name, f, hook, original)| {
                match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
                    Ok(()) => true,
                    Err(e) => {
                        tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                        false
                    }
                }
            });
            if placed {
                larp_hle::wcdemand::arm(base + c.wc_heap_allocator);
                tracing::debug!("hook: write-combined heap reserved, committed as the title allocates from it");
            }
        }
    }
}

/// Only a complete set of checked patches qualifies for Series S DLAA.
/// Back buffers still need their own budget if any of these steps fail.
fn enlarge_render_pools(c: &larp_game::hooks::Capacities, base: usize) -> bool {
    // SAFETY (every patch below): the table is for this exact image (its
    // hash), mapped at `base`; each patch replaces bytes it compares
    // first with as many, and no title code runs yet.
    let heap = c
        .wc_heap
        .iter()
        .filter(|&&(rva, size)| match unsafe {
            larp_loader::patch(base + rva, &size.to_le_bytes(), &WC_HEAP.to_le_bytes())
        } {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("hook: write-combined heap size at title+{rva:#x} not patched: {e}");
                false
            }
        })
        .count();
    tracing::debug!(
        "hook: write-combined heap of {WC_HEAP:#x} bytes in {heap} of {} rows of the title's sizes",
        c.wc_heap.len()
    );

    let table = match larp_loader::near_data(base + c.alias_page_table, ALIAS_PAGES as usize * 8) {
        Ok(table) => table,
        Err(e) => {
            tracing::warn!("hook: alias pool not enlarged: {e}");
            return false;
        }
    };
    // An instruction that addresses the table, aimed at `to`.
    let lea = |rva: usize, head: [u8; 3], to: usize| -> Option<[u8; 7]> {
        let disp = i32::try_from(to as i64 - (base + rva + 7) as i64).ok()?;
        let mut code = [0u8; 7];
        code[..3].copy_from_slice(&head);
        code[3..].copy_from_slice(&disp.to_le_bytes());
        Some(code)
    };
    let image = base + c.alias_page_table;
    let mut moved = 0;
    for &(rva, head) in &c.alias_page_table_uses {
        let done = match (lea(rva, head, image), lea(rva, head, table)) {
            (Some(old), Some(new)) => unsafe { larp_loader::patch(base + rva, &old, &new) }.map_err(|e| e.to_string()),
            _ => Err("the table of ours is out of reach".to_owned()),
        };
        if let Err(e) = done {
            tracing::warn!("hook: alias pool not enlarged: its page table's use at title+{rva:#x}: {e}");
            break;
        }
        moved += 1;
    }
    if moved < c.alias_page_table_uses.len() {
        // All four or none: the page allocation fills the table the placer reads.
        for &(rva, head) in &c.alias_page_table_uses[..moved] {
            if let (Some(old), Some(new)) = (lea(rva, head, image), lea(rva, head, table)) {
                // SAFETY: as above; the bytes written a moment ago.
                let _ = unsafe { larp_loader::patch(base + rva, &new, &old) };
            }
        }
        return false;
    }
    let pages = c
        .alias_pages
        .iter()
        .filter(|&&(rva, opcode, count)| {
            let code = |n: u32| {
                let mut code = [opcode; 5];
                code[1..].copy_from_slice(&n.to_le_bytes());
                code
            };
            match unsafe { larp_loader::patch(base + rva, &code(count), &code(ALIAS_PAGES)) } {
                Ok(()) => true,
                Err(e) => {
                    tracing::warn!("hook: alias pool page count at title+{rva:#x} not patched: {e}");
                    false
                }
            }
        })
        .count();
    if pages > 0 {
        larp_hle::alias_pool_pages(ALIAS_PAGES as usize);
    }
    tracing::debug!(
        "hook: alias pool of {ALIAS_PAGES:#x} pages ({} MiB) in {pages} of {} console models' counts, its page table moved to {table:#x}",
        ALIAS_PAGES as usize >> 4,
        c.alias_pages.len()
    );
    heap == c.wc_heap.len() && pages == c.alias_pages.len()
}

/// The budget of the block the title's back buffers are carved from, sized
/// for this run's output. `tex_backbuffers_create_q`
/// (title+0x247AD10; once, from the render thread's device init) hands a
/// budget by console class to an allocation hook, which takes one block of
/// that size and carves every back buffer from it; the title then breaks
/// unless under 2 MiB of the block is left. So the budget is the use
/// rounded up to 2 MiB, not a most: the stock Series X one (two 4K
/// buffers) starts at no other output, and the stock Series S one (a
/// 1080p set and the UI plane's 4K set) not at 4K, where the UI plane is
/// off (issue: Series S with the 4K output a Series X run saved asserted
/// at title+0x247AF2D).
///
/// Each set has two RGBA8 buffers in 128x128 tiles of 64 KiB. The title
/// uses a 4K UI plane below 4K and none at 4K. With VI-Ultrawide applied
/// the UI can have its own scale, and the leftover check is disabled.
fn backbuffer_budget(
    c: &larp_game::hooks::Capacities,
    base: usize,
    enlarged: bool,
    target: Option<crate::mods::UltrawideTarget>,
) {
    let sites = c.backbuffer_budget;
    let early = budget_now(larp_hle::settings::output_size(), target.is_some())
        .map(|(w, h)| ((w, h), patch_backbuffer_budget(&sites, base, w, h, None)));
    // The first settings apply settles any pending resolution. Patch each
    // site once and only certify the actual output for Series S DLAA.
    larp_hle::settings::on_output(move |w, h| {
        let ((w, h), ui) = backbuffer_target((w, h), target, larp_ultrawide::settle);
        let ready = match early {
            Some((size, patched)) => patched && size == (w, h),
            None => patch_backbuffer_budget(&sites, base, w, h, ui),
        };
        if enlarged && ready {
            larp_hle::dlss::render_pools_ready(w, h);
        }
    });
}

/// Even a listed mode can be superseded by the Ultrawide toggle.
fn budget_now(output: Option<(u32, u32)>, pending: bool) -> Option<(u32, u32)> {
    output.filter(|&(w, h)| !pending && larp_game::settings::title_lists(w, h))
}

fn backbuffer_target(
    title: (u32, u32),
    pending: Option<crate::mods::UltrawideTarget>,
    settle: impl FnOnce() -> bool,
) -> ((u32, u32), Option<(u32, u32)>) {
    match pending {
        Some(target) if settle() => (target.output, Some(target.ui)),
        _ => (title, None),
    }
}

fn backbuffer_budget_for(w: u32, h: u32, ui: Option<(u32, u32)>) -> Option<u32> {
    if w == 0 || h == 0 {
        return None;
    }
    let surface = |w: u32, h: u32| u64::from(w.div_ceil(128)) * u64::from(h.div_ceil(128)) * 0x10000;
    let ui_plane = if ui.is_none() && (w, h) == (3840, 2160) {
        0
    } else {
        let (ui_w, ui_h) = ui.unwrap_or_else(|| larp_game::settings::ui_plane(w, h));
        2 * surface(ui_w, ui_h)
    };
    u32::try_from((ui_plane + 2 * surface(w, h)).next_multiple_of(0x20_0000)).ok()
}

/// The back-buffer block's budget patched for a `w` x `h` output, once a run.
fn patch_backbuffer_budget(
    sites: &[(usize, u8, u32); 2],
    base: usize,
    w: u32,
    h: u32,
    ui: Option<(u32, u32)>,
) -> bool {
    let Some(size) = backbuffer_budget_for(w, h, ui) else { return false };
    let mut patched = 0;
    for &(rva, opcode, stock) in sites {
        let code = |n: u32| {
            let mut code = [opcode; 5];
            code[1..].copy_from_slice(&n.to_le_bytes());
            code
        };
        // SAFETY: the table is for this exact image, mapped at `base`; the
        // stock bytes are compared before the write; the back buffers'
        // creation, the only code that runs these, has not run yet.
        match unsafe { larp_loader::patch(base + rva, &code(stock), &code(size)) } {
            Ok(()) => patched += 1,
            Err(e) => tracing::warn!("hook: back-buffer budget at title+{rva:#x} not patched: {e}"),
        }
    }
    tracing::info!(ultrawide_ui = ?ui, "hook: back-buffer block of {size:#x} bytes for a {w}x{h} output, {patched} of 2 budgets patched");
    patched == sites.len()
}

type SlotEnsureFn = unsafe extern "system" fn(usize, u32, usize) -> usize;
type RangeLockFn = unsafe extern "system" fn(usize);

static SLOT_ENSURE_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RANGE_ALLOCATOR: std::sync::OnceLock<RangeAllocatorHook> = std::sync::OnceLock::new();

struct RangeAllocatorHook {
    object: usize,
    lock: RangeLockFn,
    unlock: RangeLockFn,
    capacity: usize,
    watermark: usize,
    head_a: usize,
    head_b: usize,
    logged: AtomicBool,
}

impl RangeAllocatorHook {
    /// The four free/alloc helpers take this same owner-counted lock. Holding
    /// it across the original call also covers the initial size reads and the
    /// tail call that consumes the slot. As in the helpers, the title must
    /// return normally for the matching unlock to run.
    unsafe fn ensure(&self, original: SlotEnsureFn, this: usize, size: u32, slot: usize) -> usize {
        // SAFETY: the caller supplies the original arguments and the mapped
        // allocator's functions, lock object and aligned globals. Snapshot
        // under the lock, but leave all logging until after the unlock.
        let (out, geometry) = unsafe {
            (self.lock)(self.object);
            let geometry = if self.logged.load(Ordering::Relaxed) {
                None
            } else {
                self.logged.store(true, Ordering::Relaxed);
                Some((
                    (self.capacity as *const u32).read_volatile(),
                    (self.watermark as *const u16).read_volatile(),
                    (self.head_a as *const u16).read_volatile(),
                    (self.head_b as *const u16).read_volatile(),
                ))
            };
            let out = original(this, size, slot);
            (self.unlock)(self.object);
            (out, geometry)
        };
        if let Some((capacity, watermark, head_a, head_b)) = geometry {
            if u32::from(head_a) + 2 == capacity && u32::from(head_b) + 1 == capacity {
                tracing::info!(capacity, watermark, head_a, head_b, "hook: range allocator geometry");
            } else {
                tracing::warn!(capacity, watermark, head_a, head_b, "hook: unexpected range allocator list heads");
            }
        }
        out
    }
}

unsafe extern "system" fn slot_ensure_locked(this: usize, size: u32, slot: usize) -> usize {
    let hook = RANGE_ALLOCATOR.get().expect("set before placing the slot detour");
    // SAFETY: the loader publishes the displaced entry before enabling the
    // detour. The caller is the title's slot ensure caller on this build.
    unsafe {
        let original = std::mem::transmute::<usize, SlotEnsureFn>(
            SLOT_ENSURE_ORIGINAL.load(Ordering::Acquire),
        );
        hook.ensure(original, this, size, slot)
    }
}

/// Serialize slot changes and reject the -1 link in the free-node test (#344).
/// Ported from larpcity/larp#709 by deebsy, based on lobomfz/VIctory-xmem#466
/// by vMohammad24 (GPL-3.0-or-later). VODKA ports by Kal0s-design and rinsrevenge.
///
/// # Safety
/// `base` must map the image identified by `blake3_hex` for the lifetime
/// of the title. Install before any thread can execute the patched code.
pub unsafe fn range_allocator(blake3_hex: &str, base: usize) {
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.range_allocator) else {
        tracing::debug!("hook: range allocator unavailable for this build");
        return;
    };
    let f = r.slot_ensure;
    let p = r.is_free_node_head;
    // Check both sites and the native lock functions before enabling either
    // change. The loader also compares the displaced bytes at each write.
    for (rva, expected) in [
        (f.rva, f.entry),
        (p.rva, p.old),
        (r.lock.rva, r.lock.entry),
        (r.unlock.rva, r.unlock.entry),
    ] {
        // SAFETY: mapped code for this exact hash, before the title runs.
        let actual =
            unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
        if actual != expected {
            tracing::warn!("hook: range allocator code mismatch at title+{rva:#x}, skipping both hooks");
            return;
        }
    }
    // SAFETY: verified entry points for the title's recursive lock operations.
    let (lock, unlock) = unsafe {
        (
            std::mem::transmute::<usize, RangeLockFn>(base + r.lock.rva),
            std::mem::transmute::<usize, RangeLockFn>(base + r.unlock.rva),
        )
    };
    let hook = RangeAllocatorHook {
        object: base + r.lock_object,
        lock,
        unlock,
        capacity: base + r.capacity,
        watermark: base + r.watermark,
        head_a: base + r.head_a,
        head_b: base + r.head_b,
        logged: AtomicBool::new(false),
    };
    if RANGE_ALLOCATOR.set(hook).is_err() {
        tracing::warn!("hook: range allocator already initialized");
        return;
    }
    // SAFETY: whole instructions with no relative operands or branch targets.
    // No title thread runs until after the detour and patch are installed.
    if let Err(error) = unsafe {
        larp_loader::detour(
            base + f.rva,
            f.entry,
            f.rip_relative,
            slot_ensure_locked as *const () as usize,
            &SLOT_ENSURE_ORIGINAL,
        )
    } {
        tracing::warn!(%error, "hook: range allocator slot detour failed, skipping both hooks");
        return;
    }
    // SAFETY: same mapped image, same-length compare and conditional branch.
    match unsafe { larp_loader::patch(base + p.rva, p.old, p.new) } {
        Ok(()) => tracing::info!("hook: range allocator slot lock and free-node guard installed"),
        Err(error) => tracing::warn!(%error, "hook: range allocator slot lock installed, free-node guard failed"),
    }
}

/// The title's functions as they were, for the detours below, and where
/// its globals for the pager's windows are.
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
static VERTEX_FILLS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static WINDOW_GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// The pager's windows as the title's globals hold them now.
fn pager_windows() -> larp_hle::streamed::Windows {
    // SAFETY: the title's globals, eight bytes each, in its mapped image
    // (their addresses were stored before any detour could run).
    let read = |i: usize| unsafe { (WINDOW_GLOBALS[i].load(Ordering::Relaxed) as *const usize).read_volatile() };
    larp_hle::streamed::Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions, alive
/// for the call.
unsafe fn physical_chunks(map: *const u8) -> Vec<(usize, usize)> {
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (chunk.add(1).read_unaligned() as usize, chunk.add(2).read_unaligned() as usize)
            })
            .collect()
    }
}

/// In place of `xmem_pager_writeback_ranges_if_unaliased_q(map)`, with the
/// layer's allocator in the pager's place (`larp_gpu::pager`): the map's
/// physical chunks are final. The title's function does nothing else on a
/// console with a GPU, and with the pager's windows one it writes the
/// chunks' cache lines back, which is the console's concern and not the
/// host's. It has no result (what it leaves in the register is the window's
/// address or its loop's counter).
extern "system" fn chunks_placed(map: *const u8) {
    // SAFETY: the map the title passed, alive for this call.
    let chunks = unsafe { physical_chunks(map) };
    larp_hle::streamed::placed(pager_windows(), &chunks);
}

/// In place of `xmem_stream_free_single_chunk_q(address, size,
/// is_physical)`: a physical chunk stops being final, then the function
/// gives it back (from then on it can be handed out again).
extern "system" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: as above, three arguments.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(RELEASE.load(Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        larp_hle::streamed::released(
            pager_windows(),
            address as usize,
            size as usize,
            larp_hle::streamed::Release::Chunk,
        );
    }
    original(address, size, is_physical)
}

/// In place of `xmem_resource_map_release_q(manager, map)`: the map's
/// physical chunks that go back other than through
/// `xmem_stream_free_single_chunk_q` (under 0x801 bytes, to the tiny slab;
/// all of a map with a page count at +2) stop being final, then the
/// function releases the map.
extern "system" fn map_released(manager: usize, map: *const u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_MAP.load(Ordering::Acquire)) };
    // SAFETY: the map the title passed, alive for this call.
    let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
    let windows = pager_windows();
    for (address, size) in chunks {
        if address != 0 && (whole || size < 0x801) {
            larp_hle::streamed::released(windows, address, size, larp_hle::streamed::Release::InMap);
        }
    }
    original(manager, map)
}

/// In place of one of the three functions that write the vertices of a
/// vertex-buffer editor copy (`fn(owner, ...)`): the function itself, then
/// the bytes of the vertex buffer of the copy the owner now shows are final
/// (`larp_gpu::streamed::filled`). The buffer has no resource of the API
/// (bind 9: `gbuf_wants_d3d_resource` is false), so its range is read from
/// the title's buffer object.
fn vertex_copy_filled<const N: usize>(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; it takes at most four integer
    // arguments and its `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(VERTEX_FILLS[N].load(Ordering::Acquire)) };
    let result = original(owner, b, c, d);
    // SAFETY: the owner the title passed, alive for this call: its current
    // copy at +32 (null if none was made), the copy's vertex buffer object
    // at +32 (null if its creation failed), which the copy keeps alive.
    let (memory, len) = unsafe {
        let copy = (owner as *const u8).add(32).cast::<usize>().read_unaligned();
        let buffer = if copy == 0 { 0 } else { (copy as *const u8).add(32).cast::<usize>().read_unaligned() };
        if buffer == 0 {
            (0, 0)
        } else {
            let buffer = resource_at(buffer as *const u8);
            (buffer.memory, buffer.len)
        }
    };
    larp_hle::streamed::filled(pager_windows(), memory, len);
    result
}

extern "system" fn vertex_copy_filled_0(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<0>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_1(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<1>(owner, b, c, d)
}

extern "system" fn vertex_copy_filled_2(owner: u64, b: u64, c: u64, d: u64) -> u64 {
    vertex_copy_filled::<2>(owner, b, c, d)
}

/// Detours the streaming pager's placement and releases of chunks in the
/// image at `base`, if it is a build we have them for: what they say makes
/// physical chunks final for the host copies (`larp_gpu::streamed`).
/// Call before the title runs.
pub fn streamed_final(blake3_hex: &str, base: usize) {
    let Some(chunks) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.streamed) else {
        tracing::warn!("hook: none for this build (streamed chunks): no streamed chunk is final");
        return;
    };
    for (slot, rva) in WINDOW_GLOBALS.iter().zip([chunks.window_a, chunks.window_size, chunks.window_b]) {
        slot.store(base + rva, Ordering::Relaxed);
    }
    // The vertex copies' fills: without them a vertex copy's piece keeps
    // the bytes it had when it was made (`larp_gpu::pieces::filled`).
    let fills = [
        ("gbuf_vertex_copy_fill_q", vertex_copy_filled_0 as *const () as usize),
        ("gbuf_vertex_copy_fill_from_editor_q", vertex_copy_filled_1 as *const () as usize),
        ("gbuf_vertex_copy_fill_b_q", vertex_copy_filled_2 as *const () as usize),
    ];
    for (((name, hook), f), original) in fills.into_iter().zip(&chunks.vertex_copy_fills).zip(&VERTEX_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => tracing::warn!(
                "hook: {name} at title+{:#x} not placed: {e}; vertex copies it fills keep the bytes \
                 they were made with (streamed chunks)",
                f.rva
            ),
        }
    }
    // The releases first: a placement detoured without them would leave
    // ranges final after their release.
    let detours = [
        ("xmem_stream_free_single_chunk_q", &chunks.release, chunk_released as *const () as usize, &RELEASE),
        ("xmem_resource_map_release_q", &chunks.release_map, map_released as *const () as usize, &RELEASE_MAP),
    ];
    for (name, f, hook, original) in detours {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (streamed chunks)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; no streamed chunk is final \
                     (streamed chunks)",
                    f.rva
                );
                return;
            }
        }
    }
    let f = &chunks.place;
    // SAFETY: as above; the function is replaced for good (its entry is
    // compared first).
    match unsafe { larp_loader::replace(base + f.rva, f.entry, chunks_placed as *const () as usize) } {
        Ok(()) => tracing::debug!(
            "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} replaced (streamed chunks)",
            f.rva
        ),
        Err(e) => {
            tracing::warn!(
                "hook: xmem_pager_writeback_ranges_if_unaliased_q at title+{:#x} not replaced: {e}; no \
                 streamed chunk is final (streamed chunks)",
                f.rva
            );
            return;
        }
    }
}

/// Where the title keeps what the replacements of its pager read: the
/// windows' bases and size, the prereserved window and its size (offsets
/// resolved to addresses), and the functions the readback's destination
/// calls.
static PAGER_GLOBALS: std::sync::OnceLock<PagerGlobals> = std::sync::OnceLock::new();

struct PagerGlobals {
    window_a: usize,
    window_size: usize,
    window_b: usize,
    prereserved: usize,
    prereserved_size: usize,
    readback: larp_game::hooks::ReadbackCalls,
    base: usize,
}

fn pager_globals() -> &'static PagerGlobals {
    PAGER_GLOBALS.get().expect("set before the replacements are placed")
}

/// In place of `xmem_pager_init(window_size, pool_size)`: the arena of the
/// layer's allocator, of the window's size (the prereserved window's, which
/// overrides the argument as in the title's code), in the title's window's
/// address range (XMem flags 0x21: from 4 GiB to 2^40), published as both
/// windows; no pool, no pool view, no queue. Beside it, by the same call,
/// the range of the pieces' addresses (`larp_gpu::pieces`), of the
/// same size: reserved, never backed. 0 if the windows are set already, or
/// the arena cannot be reserved (said).
extern "system" fn pager_init(window_size: u64, _pool_size: u64) -> u64 {
    let g = pager_globals();
    // SAFETY: the title's globals, eight bytes each, in its mapped image.
    let read = |at: usize| unsafe { (at as *const u64).read_volatile() };
    if read(g.window_a) != 0 {
        return 0;
    }
    let (pre, pre_size) = (read(g.prereserved), read(g.prereserved_size));
    let size = if pre != 0 && pre_size != 0 { pre_size } else { window_size } as usize;
    const MEM_RESERVE: u32 = 0x2000;
    const PAGE_READWRITE: u32 = 4;
    let arena =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if arena.is_null() {
        larp_hle::pager::not_reserved(size);
        return 0;
    }
    larp_hle::pager::open(arena as usize, size);
    let pieces =
        larp_hle::modules::xmem::XMemVirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, 0x21, PAGE_READWRITE);
    if pieces.is_null() {
        larp_hle::pieces::not_reserved(size);
    } else {
        larp_hle::pieces::open(pieces as usize, size);
    }
    // SAFETY: the title's globals, as above; no title thread reads them
    // before the init returns.
    unsafe {
        (g.window_size as *mut u64).write_volatile(size as u64);
        (g.window_b as *mut u64).write_volatile(arena as u64);
        (g.window_a as *mut u64).write_volatile(arena as u64);
    }
    1
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`.
extern "system" fn pager_alloc_map(_cmds: usize, map: *mut u8) -> u64 {
    // SAFETY: the title's resource map, alive for the call.
    u64::from(unsafe { larp_hle::pager::alloc_map(map) })
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`.
extern "system" fn pager_free_map(_cmds: usize, map: *mut u8) {
    // SAFETY: as above.
    unsafe { larp_hle::pager::free_map(map) }
}

/// In place of `xmem_pager_span_encode(address, size)`: no span of pool
/// pages, so every read names its destination by address.
extern "system" fn pager_span_encode(_address: u64, _size: u64) -> u64 {
    0
}

/// In place of `xmem_readback_item_alloc_dest_q(item)` (0x1409799E0, read
/// in its disassembly): it sizes the item and says where the CPU reads the
/// texture, as the title's does with three differences. The copy into a
/// block of the general heap is made whenever `tex_readback_copy_wanted_q`
/// says so (the title's test that window A is not window B is gone: the
/// card's memory is apart from the processor's here, always); the
/// texture's address is taken as it is (the title moves one in window B
/// into window A; the allocator's arena is both windows); and an item over
/// a texture the card writes reads a block of the layer's (below).
///
/// The item (`rage_tex_readback_item`): +8 its descriptor (width +8, height
/// +0xA, depth +0xC, dimension +0xE, format +0xF), +0x18 the CPU's source,
/// +0x24 the size, +0x30 the texture, +0x38 the getter, +0x40 the mip
/// (eight bytes copied), +0x48 the kind, +0x50 the copy's destination,
/// +0x58 the row pitch. The texture (`rage_gpu_resource`): +8 the count,
/// +0xC the stride (low 12 bits), +0xE the bind flags, +0x10 the memory
/// flags, +0x18 the memory, +0x20 the resource, +0x30 the attribute list,
/// +0x38 its descriptor, whose byte +0xC (+0x44) holds the flags.
extern "system" fn readback_dest(item: *mut u8) -> u64 {
    let g = pager_globals();
    let calls = &g.readback;
    let at = |rva: usize| g.base + rva;
    // SAFETY: the title's functions at their offsets in this build, with
    // the signatures read in their disassembly.
    let (substitute, blocks, bits, getter, set_getter, copy_wanted, new16, plain_size) = unsafe {
        (
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.substitute)),
            std::mem::transmute::<usize, extern "system" fn(u32, u32, u32) -> u32>(at(calls.blocks)),
            std::mem::transmute::<usize, extern "system" fn(u32) -> u32>(at(calls.bits)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> usize>(at(calls.getter)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8, usize)>(at(calls.set_getter)),
            std::mem::transmute::<usize, extern "system" fn(usize, u8) -> u64>(at(calls.copy_wanted)),
            std::mem::transmute::<usize, extern "system" fn(u64) -> u64>(at(calls.new16)),
            std::mem::transmute::<usize, extern "system" fn(*mut u8) -> u32>(at(calls.plain_size)),
        )
    };
    // SAFETY: the item the title passed and its texture, alive for the call,
    // at the offsets above.
    unsafe {
        let mut format = u32::from(item.add(0xF).read());
        if (format <= 0x37 && (0x0080_0100_0010_0000u64 >> format) & 1 != 0) || format == 0x76 {
            format = substitute(format);
            item.add(0xF).write(format as u8);
        }
        let texture = item.add(0x30).cast::<*mut u8>().read_unaligned();
        // Block-compressed formats (BC1 to BC5, BC6H and BC7, and 121 to 124):
        // a row of blocks is four rows of pixels.
        let bc = (format.wrapping_sub(0x46) as u8) < 0xF
            || (format.wrapping_sub(0x5E) as u8) < 6
            || (format.wrapping_sub(0x79) as u8) < 4;
        let shift = u32::from(bc) * 2;
        let width = blocks(u32::from(item.add(8).cast::<u16>().read_unaligned()), format, 0);
        let height = blocks(u32::from(item.add(0xA).cast::<u16>().read_unaligned()), format, 0);
        // Bits times width, in bytes (per row of blocks for a compressed
        // format), on 256 bytes, at least 256.
        let row = (bits(format).wrapping_mul(width) >> ((shift ^ 3) & 31)).wrapping_add(0xFF) & 0xFFFF_FF00;
        let pitch = if row >= 0x101 { row } else { 0x100 };
        item.add(0x58).cast::<u32>().write_unaligned(pitch);
        let depth =
            if item.add(0xE).read() == 3 { u32::from(item.add(0xC).cast::<u16>().read_unaligned()) } else { 1 };
        item.add(0x24).cast::<u32>().write_unaligned(depth.wrapping_mul(height).wrapping_mul(pitch >> shift));
        item.add(0x50).cast::<u64>().write_unaligned(0);
        // A texture the card writes: the console's reader read its memory
        // in place, through a layout of the texture's. Here the item reads
        // a block of the layer's holding the item's level, rows in order at
        // the item's pitch (`crate::copyback::item_block`), through the
        // layout of the item's description (its level the first) in the
        // plain layout: swizzle mode (byte 8) 0 and flags byte 0xC without
        // 0x10, which would force a tiled mode (`tex_desc_to_d3d_desc`).
        let resource = texture.add(0x20).cast::<usize>().read_unaligned();
        if crate::copyback::card_written(resource) {
            let mut block = [0u64; 4];
            let b = block.as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(item.add(8).cast_const(), b, 14);
            b.add(8).write(0);
            b.add(0xC).write(b.add(0xC).read() & !0x10);
            b.add(0xE).write(texture.add(0x10).read() & 3);
            b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
            b.add(0x1C).write(item.add(0x48).read());
            let layout = getter(b);
            set_getter(item, layout);
            return crate::copyback::item_block(item as usize, resource, layout);
        }
        // The getter's block: the texture's descriptor (its first 14
        // bytes), the memory flags' low two bits, the item's mip (eight
        // bytes), the bind flags, the kind. The title leaves byte 15 and
        // the last three as its stack held them; here they are 0.
        let mut block = [0u64; 4];
        let b = block.as_mut_ptr().cast::<u8>();
        b.cast::<u64>().write_unaligned(texture.add(0x38).cast::<u64>().read_unaligned());
        b.add(6).cast::<u64>().write_unaligned(texture.add(0x3E).cast::<u64>().read_unaligned());
        b.add(0xE).write(texture.add(0x10).read() & 3);
        b.add(0x10).cast::<u64>().write_unaligned(item.add(0x40).cast::<u64>().read_unaligned());
        b.add(0x18).cast::<u32>().write_unaligned(u32::from(texture.add(0xE).cast::<u16>().read_unaligned()));
        b.add(0x1C).write(item.add(0x48).read());
        set_getter(item, getter(b));
        let mut memory = texture.add(0x18).cast::<u64>().read_unaligned();
        if memory == 0 {
            // The resource's GPU address (its vtable's +88).
            let resource = texture.add(0x20).cast::<*mut usize>().read_unaligned();
            let vtable = resource.read() as *const usize;
            let gpu_address: extern "system" fn(*mut usize) -> u64 = std::mem::transmute(vtable.add(11).read());
            memory = gpu_address(resource);
        }
        let bytes = u32::from(texture.add(0xC).cast::<u16>().read_unaligned() & 0xFFF)
            .wrapping_mul(texture.add(8).cast::<u32>().read_unaligned());
        if copy_wanted(texture.add(0x30).cast::<usize>().read_unaligned(), texture.add(0x44).read()) != 0 {
            memory = new16(u64::from(bytes));
            item.add(0x50).cast::<u64>().write_unaligned(memory);
        }
        item.add(0x18).cast::<u64>().write_unaligned(memory);
        let size = if bytes != 0 { bytes } else { plain_size(item.add(8)) };
        item.add(0x24).cast::<u32>().write_unaligned(size);
        u64::from(size)
    }
}

/// Replaces the streaming pager's entry points in the image at `base` with
/// the layer's allocator (`larp_gpu::pager`). All or none: every entry
/// is compared before the first is written. The layer serves streamed
/// memory only through the allocator, so a build with no table, or an
/// image whose entries are not the code the table names, is an error that
/// stops the run. Call before the title runs, and before
/// [`streamed_final`], which follows it.
/// `budget`: the category-scaling target the launch asked for, in bytes
/// (`larp_gpu::pager`). The native total pool is preserved for required loads.
pub fn stream_pager(blake3_hex: &str, base: usize, budget: Option<u64>) -> Result<(), String> {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.stream_pager) else {
        return Err("no table of the streaming pager's entry points for this build (stream pager): the layer serves \
                    streamed memory only through its allocator in the pager's place"
            .into());
    };
    let replacements = [
        ("xmem_pager_init", p.init, pager_init as *const () as usize),
        ("xmem_pager_alloc_resource_map", p.alloc_map, pager_alloc_map as *const () as usize),
        ("xmem_pager_free_resource_map", p.free_map, pager_free_map as *const () as usize),
        ("xmem_pager_span_encode", p.span_encode, pager_span_encode as *const () as usize),
        ("xmem_readback_item_alloc_dest_q", p.readback_dest, readback_dest as *const () as usize),
    ];
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = replacements
        .iter()
        .find(|(_, f, _)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f, _)) = differs {
        return Err(format!(
            "{name} at title+{:#x} is not the code the table names (stream pager): the layer serves streamed memory \
             only through its allocator in the pager's place",
            f.rva
        ));
    }
    let _ = PAGER_GLOBALS.set(PagerGlobals {
        window_a: base + p.window_a,
        window_size: base + p.window_size,
        window_b: base + p.window_b,
        prereserved: base + p.prereserved,
        prereserved_size: base + p.prereserved_size,
        readback: p.readback_calls,
        base,
    });
    larp_hle::pager::install(
        larp_hle::pager::Title {
            lock: base + p.lock,
            lock_fn: base + p.lock_fn,
            unlock_fn: base + p.unlock_fn,
            used: base + p.used,
            budget: base + p.budget,
            starved: base + p.starved,
            peak: base + p.peak,
            categories: base + p.categories,
        },
        larp_hle::modules::dstorage::destination_in_flight,
        budget,
    );
    for (name, f, hook) in replacements {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, its entries compared above, and no title code runs yet.
        match unsafe { larp_loader::replace(base + f.rva, f.entry, hook) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} replaced (stream pager)", f.rva),
            // With some replaced and not all, hand-outs and releases would
            // go to two allocators.
            Err(e) => panic!("{name} at title+{:#x} not replaced after its entry was compared: {e}; the pager would be \
                              half replaced", f.rva),
        }
    }
    Ok(())
}

/// The title's function that calls a render phase, as it was; the offset
/// of the phase's number in its record; and for each number the names of
/// its zone on the card's rows and of its zone on the recording thread.
static PHASE_INVOKE: AtomicUsize = AtomicUsize::new(0);
static PHASE_ID: AtomicUsize = AtomicUsize::new(0);
static PHASE_NAMES: std::sync::OnceLock<Vec<(&'static str, &'static str)>> = std::sync::OnceLock::new();

/// Both serial and parallel recording go through here. Raise priority only
/// for the call itself when requested, leaving deferred replay workers alone.
extern "system" fn phase_invoke(phase: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(PHASE_INVOKE.load(Ordering::Acquire)) };
    let record = || larp_hle::modules::placement::with_recording_priority(|| original(phase));
    if !larp_tracy::ON {
        return record();
    }
    // SAFETY: the title's record of the phase, which it is about to read.
    let id = unsafe { ((phase + PHASE_ID.load(Ordering::Relaxed)) as *const u32).read_unaligned() };
    let names = PHASE_NAMES.get().and_then(|names| names.get(id as usize)).copied();
    let _zone = larp_tracy::Zone::named(names.map_or("title records a phase", |n| n.1));
    let before = larp_hle::cardzones::title_records(names.map(|n| n.0));
    let result = record();
    larp_hle::cardzones::title_records(before);
    result
}

/// Install the phase hook for profiling or opt-in recording priority.
/// Call before the title runs.
pub fn render_phases(blake3_hex: &str, base: usize) {
    let priority = larp_hle::modules::placement::recording_priority_enabled();
    if !larp_tracy::ON && !priority {
        return;
    }
    let Some(phases) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases) else {
        tracing::warn!(priority, "hook: no render phase hook for this build");
        return;
    };
    if larp_tracy::ON {
        name_phases(phases);
    }
    let f = phases.invoke;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, phase_invoke as *const () as usize, &PHASE_INVOKE) } {
        Ok(()) => tracing::info!(priority, "hook: frame_render_phase_invoke at title+{:#x} (render phases)", f.rva),
        Err(e) => tracing::warn!(priority, "hook: frame_render_phase_invoke at title+{:#x} not placed: {e}", f.rva),
    }
}

/// Group profiler zones by the title's render phase.
fn name_phases(phases: larp_game::hooks::RenderPhases) {
    PHASE_ID.store(phases.id, Ordering::Relaxed);
    let _ = PHASE_NAMES.set(
        (0..256u32)
            .map(|id| -> (&'static str, &'static str) {
                let text = match phases.names.iter().find(|(n, _)| *n == id) {
                    Some((_, name)) => format!("phase {id}: {name}"),
                    None => format!("phase {id}"),
                };
                let recorded = format!("title records {text}");
                (Box::leak(text.into_boxed_str()), Box::leak(recorded.into_boxed_str()))
            })
            .collect(),
    );
}

/// `frame_render_phases_create` as it was.
static PHASES_CREATE: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_render_phases_create()`: the function, which ends
/// with the title's own wait for all its pipeline jobs, then the layer's
/// wait for the host pipelines of what it created
/// (`larp_gpu::pipeline`, `make::wait_until_all_made`).
extern "system" fn phases_created() -> u64 {
    // SAFETY: the function as it was; it takes no argument.
    let original: extern "system" fn() -> u64 = unsafe { std::mem::transmute(PHASES_CREATE.load(Ordering::Acquire)) };
    larp_gpu::pipeline::with_render_phase_preloads(|| {
        let result = original();
        larp_hle::modules::d3d12x::wait_until_all_made();
        result
    })
}

/// Detours the routine that builds the title's render phases in the image
/// at `base`, if it is a build we have it for: the title then waits there
/// for the host pipelines too, and its world does not start before they
/// are made. Call before the title runs.
pub fn render_phases_create(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a first run's world starts while its pipelines are still being made";
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.render_phases_create) else {
        tracing::warn!("hook: none for this build (frame_render_phases_create): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, phases_created as *const () as usize, &PHASES_CREATE) } {
        Ok(()) => {
            // Only a successfully installed loading barrier can replace the menu input hold.
            larp_gpu::pipeline::render_phase_wait_installed();
            tracing::info!("pipelines: menu input enabled during startup, waiting at render phases");
        }
        Err(e) => tracing::warn!("hook: frame_render_phases_create at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

/// `frame_game_state_ingame_tick_q` as it was.
static INGAME_TICK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_game_state_ingame_tick_q(state)`: the function,
/// between the driver's sleep with the start of a frame's simulation and
/// that simulation's end (`larp_gpu::reflex`).
extern "system" fn ingame_ticking(state: usize) -> usize {
    // SAFETY: the function as it was; its caller passes the state alone.
    let original: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(INGAME_TICK.load(Ordering::Acquire)) };
    #[cfg(feature = "diagnostics")]
    larp_gpu::ticks::entered();
    larp_hle::reflex::tick_begin();
    #[cfg(feature = "diagnostics")]
    larp_gpu::ticks::calling();
    let result = original(state);
    #[cfg(feature = "diagnostics")]
    larp_gpu::ticks::returned();
    larp_hle::reflex::tick_end();
    result
}

/// `frame_post_frame_token` as it was.
static POST_FRAME_TOKEN: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_post_frame_token(token)`, which the render thread
/// calls as it begins a frame: the frame takes its number
/// (`larp_gpu::reflex`), a change of upscaler not yet taken asks for the
/// title's frame reset (`larp_gpu::dlss` `render_frame_begins`), then
/// the function, which posts the item the submit thread runs.
extern "system" fn frame_token_posting(token: u64) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(POST_FRAME_TOKEN.load(Ordering::Acquire)) };
    larp_hle::reflex::frame_posted(token);
    larp_hle::dlss::render_frame_begins();
    original(token)
}

/// Detours the title's in-game tick and its render thread's posting of a
/// frame's token item in the image at `base`, if it is a build we have them
/// for: the driver's low latency mode then decides when a frame's
/// simulation starts, the frame's number goes with it to its present, and
/// the render thread's frame begin is where the upscaler asks for a frame reset
/// (the third place, the frame heaps' flip, is a heap event's hook). Call
/// before the title runs.
pub fn reflex(blake3_hex: &str, base: usize) {
    let hooks = larp_game::hooks::hooks(blake3_hex);
    const NO_TICK: &str = "Reflex's markers have no simulation and its sleep is not called";
    const NO_POST: &str = "no present carries its tick's frame number, and a change of upscaler waits for the next start";
    let places = [
        ("frame_game_state_ingame_tick_q", hooks.and_then(|h| h.ingame_tick), ingame_ticking as *const () as usize, &INGAME_TICK, NO_TICK),
        ("frame_post_frame_token", hooks.and_then(|h| h.post_frame_token), frame_token_posting as *const () as usize, &POST_FRAME_TOKEN, NO_POST),
    ];
    for (name, function, replacement, original, without) in places {
        let Some(f) = function else {
            tracing::warn!("hook: none for this build ({name}): {without}");
            continue;
        };
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, replacement, original) } {
            Ok(()) => {
                tracing::debug!("hook: {name} at title+{:#x} (Reflex)", f.rva);
                #[cfg(feature = "diagnostics")]
                if std::ptr::eq(original, &INGAME_TICK) {
                    larp_gpu::ticks::configure();
                }
                if std::ptr::eq(original, &POST_FRAME_TOKEN) {
                    larp_hle::dlss::render_thread_hooked();
                }
            }
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {without}", f.rva),
        }
    }
}

/// The two functions that bind a global block's shared table, as they
/// were; where the title's byte per block is and how many blocks there are;
/// the lock one thread holds while a block's table is rewritten; first
/// binds that took the lock, and those of them that found another thread
/// holding it.
static GLOBAL_TABLE_BINDS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_WRITTEN: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];
static GLOBAL_TABLE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static GLOBAL_TABLE_COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
thread_local! {
    /// This thread is inside a bind that holds the lock (a block's setter
    /// may bind another block).
    static GLOBAL_TABLE_INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// In place of `desc_global_table_bind_gfx_q(context, block)` and
/// `desc_global_table_bind_compute_q(context, block)`: the function, with
/// one thread at a time in it while the block's byte says its table is not
/// written this frame. The first thread rewrites the table and sets the
/// byte; the others wait, find the byte set and bind the address alone, so
/// no thread rewrites a table that another already records draws from
/// (`larp_game::hooks::GlobalTables`). A bind that finds the byte set
/// takes no lock: the byte is set after the last entry is written.
///
/// The title takes no lock here: two threads that find the byte clear both
/// rewrite the table, and a rewrite first writes the entry of the render
/// slot's state as the null view and then puts a view of a fresh copy
/// there. The console's card reads the entries when the lists run, after
/// every rewrite; the layer reads them as each draw is recorded
/// (`larp_gpu` `table_lists`), where a draw on one thread met another
/// thread's rewrite and read that entry as null for one frame.
fn global_table_bound<const N: usize>(context: u64, block: u64) -> u64 {
    // SAFETY: the function as it was, two integer arguments.
    let original: extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(GLOBAL_TABLE_BINDS[N].load(Ordering::Acquire)) };
    let index = block as u32 as usize;
    let written = index < GLOBAL_TABLE_WRITTEN[1].load(Ordering::Relaxed)
        // SAFETY: the title's array of a byte per block, in its image.
        && unsafe { ((GLOBAL_TABLE_WRITTEN[0].load(Ordering::Relaxed) + index) as *const u8).read_volatile() } & 1 != 0;
    if written || GLOBAL_TABLE_INSIDE.get() {
        return original(context, block);
    }
    let held = match GLOBAL_TABLE_LOCK.try_lock() {
        Ok(held) => held,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let waited = GLOBAL_TABLE_COUNTS[1].fetch_add(1, Ordering::Relaxed) + 1;
            if waited.is_power_of_two() {
                tracing::debug!(
                    "global tables: a frame's first bind found another thread in one {waited} times so far, of {} \
                     first binds",
                    GLOBAL_TABLE_COUNTS[0].load(Ordering::Relaxed) + 1
                );
            }
            GLOBAL_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
        }
    };
    GLOBAL_TABLE_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    // Lists written down (`LARP_DEFER_LISTS`): the tables the rewrite writes
    // are kept from the draws being translated until it ends. Under the lock
    // above: one rewrite at a time takes the tables' locks.
    let drained = larp_hle::thin_drain();
    GLOBAL_TABLE_INSIDE.set(true);
    let result = original(context, block);
    GLOBAL_TABLE_INSIDE.set(false);
    drop(drained);
    drop(held);
    result
}

extern "system" fn global_table_bound_gfx(context: u64, block: u64) -> u64 {
    global_table_bound::<0>(context, block)
}

extern "system" fn global_table_bound_compute(context: u64, block: u64) -> u64 {
    global_table_bound::<1>(context, block)
}

/// Detours the two functions that bind a global block's shared table in
/// the image at `base`, if it is a build we have them for, so that one
/// thread rewrites a block's table in a frame and no other thread records
/// from it meanwhile. Call before the title runs.
pub fn global_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "threads that record may rewrite a shared table of views while another reads it";
    let Some(tables) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.global_tables) else {
        tracing::warn!("hook: none for this build (global tables): {WITHOUT}");
        return;
    };
    GLOBAL_TABLE_WRITTEN[0].store(base + tables.written, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(tables.blocks, Ordering::Relaxed);
    let binds = [
        ("desc_global_table_bind_gfx_q", global_table_bound_gfx as *const () as usize),
        ("desc_global_table_bind_compute_q", global_table_bound_compute as *const () as usize),
    ];
    for (((name, hook), f), original) in binds.into_iter().zip(&tables.binds).zip(&GLOBAL_TABLE_BINDS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (global tables)", f.rva),
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT} (global tables)", f.rva),
        }
    }
}

/// The two fill functions as they were (graphics, async compute).
static TABLE_FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// In place of a descriptor table fill `fn(binding block, layout, table)`:
/// the function fills the table, then the layer is told the table and its
/// layout, for the bind that follows on this thread
/// (`larp_gpu::tablefill`).
fn table_filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes.
    let original: extern "system" fn(u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TABLE_FILLS[N].load(Ordering::Acquire)) };
    let result = original(block, layout, table);
    larp_hle::tablefill::filled(table, layout);
    result
}

extern "system" fn table_filled_gfx(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<0>(block, layout, table)
}

extern "system" fn table_filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    table_filled::<1>(block, layout, table)
}

/// Detours the two functions that fill a transient descriptor table in the
/// image at `base`, and places the title's array of persistent tables, so
/// that the layer is told what each table a draw binds holds. Without them
/// (another build, or a detour not placed) no transient table is described
/// and every draw or dispatch that reads one is dropped: the layer has no
/// other way to a table's contents. Call before the title runs.
pub fn descriptor_tables(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "every draw or dispatch that reads a transient descriptor table is dropped";
    let Some(tables) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.descriptor_tables) else {
        tracing::error!("hook: none for this build (descriptor table fills): {WITHOUT}");
        return;
    };
    larp_hle::tablefill::persistent_tables(
        base + tables.objects,
        tables.count,
        base + tables.made,
        tables.layout_at,
        tables.table_at,
    );
    let fills = [
        ("descriptor_table_fill", table_filled_gfx as *const () as usize),
        ("cctx_descriptor_table_fill_impl", table_filled_compute as *const () as usize),
    ];
    for (((name, hook), f), original) in fills.into_iter().zip(&tables.fills).zip(&TABLE_FILLS) {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (descriptor tables)", f.rva),
            Err(e) => tracing::error!("hook: {name} at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
        }
    }
}

/// The title's functions as they were, for the write-combined heap's
/// detours below.
#[cfg(feature = "diagnostics")]
static RING_LOCK: AtomicUsize = AtomicUsize::new(0);
static TEX_UNLOCK: AtomicUsize = AtomicUsize::new(0);
static RELEASE_PARTS: AtomicUsize = AtomicUsize::new(0);
static RING_FILL: AtomicUsize = AtomicUsize::new(0);
static BUFFER_RELEASE: AtomicUsize = AtomicUsize::new(0);
/// The functions that make rings whose members are taken, as they were.
static TAKEN_RINGS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
/// The functions that make rings whose members are buffer objects, as they
/// were.
static OBJECT_RINGS: [AtomicUsize; 1] = [const { AtomicUsize::new(0) }; 1];
/// The open-lock diagnostic's rings: where their globals are, and their
/// offsets in the image (their names).
#[cfg(feature = "diagnostics")]
static WATCHED_RINGS: [(AtomicUsize, AtomicUsize); 2] = [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; 2];

/// A title buffer's fields the write-combined heap's events need, as
/// `larp_game::hooks::WcHeapWrites` lays them out, and its bind flags
/// (+0xE, two bytes) for the diagnostics.
///
/// # Safety
/// `resource` is a resource object the title passed to one of its
/// functions, alive for the call.
pub(crate) unsafe fn resource_at(resource: *const u8) -> larp_hle::wcheap::Resource {
    // SAFETY: by the contract, the object's header.
    unsafe {
        let count = resource.add(8).cast::<u32>().read_unaligned() as usize;
        let stride = (resource.add(0xC).cast::<u16>().read_unaligned() & 0xFFF) as usize;
        larp_hle::wcheap::Resource {
            mem_flags: resource.add(0x10).cast::<u16>().read_unaligned(),
            bind: resource.add(0xE).cast::<u16>().read_unaligned(),
            memory: resource.add(0x18).cast::<u64>().read_unaligned() as usize,
            len: count * stride,
        }
    }
}

/// A title lock as it is now (`rage_tex_lock`).
///
/// # Safety
/// `lock` is a lock the title passed to one of its functions, alive for
/// the call; its resource, if not null, is alive too.
pub(crate) unsafe fn lock_at(lock: *const u8) -> larp_hle::wcheap::Lock {
    // SAFETY: by the contract, the lock's 64 bytes and its resource.
    unsafe {
        let resource = lock.add(0x30).cast::<u64>().read_unaligned() as *const u8;
        larp_hle::wcheap::Lock {
            ptr: lock.cast::<u64>().read_unaligned() as usize,
            size: lock.add(0x18).cast::<u32>().read_unaligned() as usize,
            mode: lock.add(0x3C).read(),
            resource: (!resource.is_null()).then(|| resource_at(resource)),
        }
    }
}

/// In place of `gbuf_ring_lock_write(ring, lock) -> bool` (diagnostics
/// builds): the function (which ends in `tex_lock`, told above), then a
/// lock of a watched ring is told to the open-lock diagnostic.
#[cfg(feature = "diagnostics")]
extern "system" fn ring_locked(ring: usize, lock: *mut u8) -> u64 {
    // SAFETY: as above, two arguments.
    let original: extern "system" fn(usize, *mut u8) -> u64 =
        unsafe { std::mem::transmute(RING_LOCK.load(Ordering::Acquire)) };
    let result = original(ring, lock);
    if result & 0xff != 0 {
        watched_ring_locked(ring, lock);
    }
    result
}

/// A ring lock that succeeded, if the ring is one the open-lock
/// diagnostic watches: its member locked, its members and its counter.
#[cfg(feature = "diagnostics")]
fn watched_ring_locked(ring: usize, lock: *const u8) {
    for (global, name) in &WATCHED_RINGS {
        let global = global.load(Ordering::Relaxed);
        // SAFETY: the title's global, eight bytes in its mapped image.
        if global == 0 || unsafe { (global as *const usize).read_volatile() } != ring {
            continue;
        }
        // SAFETY: the ring the title locked and the lock it passed, alive
        // for this call (`rage_gpu_buffer_ring`: members +0, flags +0x18,
        // counter +0x20; the lock's resource +0x30; a member's memory
        // +0x18).
        unsafe {
            let ring_at = ring as *const u8;
            let count: u8 = if ring_at.add(0x18).cast::<u32>().read_unaligned() & 2 != 0 { 3 } else { 2 };
            let resource = lock.add(0x30).cast::<usize>().read_unaligned();
            let mut members = [0usize; 3];
            let mut member = None;
            for i in 0..count as usize {
                let buffer = ring_at.add(8 * i).cast::<usize>().read_unaligned();
                if buffer != 0 {
                    members[i] = (buffer as *const u8).add(0x18).cast::<usize>().read_unaligned();
                }
                if buffer == resource {
                    member = Some(i as u8);
                }
            }
            let counter = ring_at.add(0x20).cast::<u64>().read_unaligned();
            larp_hle::wcheap::watched_ring_locked(name.load(Ordering::Relaxed), ring, member, members, count, counter);
        }
        return;
    }
}

/// In place of `tex_unlock(lock)`: the end of the write window is told,
/// then the function runs with the lock's mode left for the Unmap it makes
/// (the texture events take it there: `tex_lock` never passes the mode to
/// the API), and the mode is taken back after it.
extern "system" fn tex_unlocking(lock: *mut u8) -> u64 {
    // SAFETY: as above, one argument; `rax` is passed back as it comes.
    let original: extern "system" fn(*mut u8) -> u64 =
        unsafe { std::mem::transmute(TEX_UNLOCK.load(Ordering::Acquire)) };
    // SAFETY: the lock the title passed, alive for this call.
    let l = unsafe { lock_at(lock) };
    larp_hle::wcheap::unlocking(l);
    larp_hle::texevents::unlocking(Some(l.mode));
    let result = original(lock);
    larp_hle::texevents::unlocking(None);
    result
}

/// In place of `gbuf_release(buffer)`: a buffer on borrowed memory is told
/// released (one that owns its memory is told by `gbuf_release_parts`,
/// which this calls) and a buffer over streamed memory ended, its piece
/// with it (`larp_gpu::pieces`: this is where the title ends a buffer
/// object's resource, from every class's destructor and for an object it
/// makes again); then the function runs.
extern "system" fn buffer_released(buffer: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(BUFFER_RELEASE.load(Ordering::Acquire)) };
    // SAFETY: the buffer the title passed, alive for this call.
    let resource = unsafe { resource_at(buffer) };
    larp_hle::pieces::ended(buffer as usize, resource.memory);
    larp_hle::wcheap::buffer_releasing(resource);
    original(buffer)
}

/// In place of `gbuf_ring_fill(ring, flags, factory) -> bool`: the buffers
/// created while it runs on this thread are ring members.
extern "system" fn ring_filled(ring: *mut u8, flags: u32, factory: *const u8) -> u64 {
    // SAFETY: as above, three arguments; `rax` passed back.
    let original: extern "system" fn(*mut u8, u32, *const u8) -> u64 =
        unsafe { std::mem::transmute(RING_FILL.load(Ordering::Acquire)) };
    larp_hle::wcheap::ring_filling(true);
    let result = original(ring, flags, factory);
    larp_hle::wcheap::ring_filling(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// taken (at most three arguments; the four argument registers are passed
/// as found): the ring members made while it runs on this thread are the
/// GPU's.
extern "system" fn taken_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(TAKEN_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::taken_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::taken_rings_making(false);
    result
}

/// In place of function `N` of those that make rings whose members are
/// buffer objects despite their bind (at most three arguments; the four
/// argument registers are passed as found): the ring members made while it
/// runs on this thread are in the CPU-written class.
extern "system" fn object_rings_made<const N: usize>(a: u64, b: u64, c: u64, d: u64) -> u64 {
    // SAFETY: the function as it was; `rax` passed back.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(OBJECT_RINGS[N].load(Ordering::Acquire)) };
    larp_hle::wcheap::object_rings_making(true);
    let result = original(a, b, c, d);
    larp_hle::wcheap::object_rings_making(false);
    result
}

/// In place of `gbuf_release_parts(parts)`: the buffer's memory is told
/// released, then the function gives it back.
extern "system" fn buffer_parts_released(parts: *const u8) -> u64 {
    // SAFETY: as above, one argument; `rax` passed back.
    let original: extern "system" fn(*const u8) -> u64 =
        unsafe { std::mem::transmute(RELEASE_PARTS.load(Ordering::Acquire)) };
    // SAFETY: the parts record the title passed, alive for this call.
    let (memory, cpu_kind) =
        unsafe { (parts.add(0x18).cast::<u64>().read_unaligned() as usize, parts.add(0x10).read()) };
    larp_hle::wcheap::released(memory, cpu_kind);
    original(parts)
}

/// Detours the write-combined heap's write windows (`gbuf_ring_lock_write`,
/// `tex_unlock`) and its buffers' release in the image at `base`, if it is
/// a build we have them for, and has the replacements of `tex_lock` and
/// `gbuf_create_resource` tell their events (`crate::pieces`): what they
/// say makes buffers there final for the host copies
/// (`larp_gpu::wcheap`). Call before the title runs.
pub fn wcheap_final(blake3_hex: &str, base: usize) {
    let Some(writes) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.wcheap) else {
        tracing::warn!("hook: none for this build (write-combined heap): nothing in the write-combined heap is final");
        return;
    };
    // The ends first: the release (without it a range would stay final
    // over memory handed to another owner), the unlock, then the lock's
    // event and the ring fill, then the creation's event. A failure leaves
    // the rest unplaced, and what is placed makes nothing final without
    // what follows it. The ring fill goes before the creation's event:
    // without it a ring member could not be told apart from a buffer the GPU
    // is given, and no creation is seen.
    let detours = [
        ("gbuf_release_parts", &writes.release, buffer_parts_released as *const () as usize, &RELEASE_PARTS),
        ("tex_unlock", &writes.unlock, tex_unlocking as *const () as usize, &TEX_UNLOCK),
        ("gbuf_ring_fill", &writes.ring_fill, ring_filled as *const () as usize, &RING_FILL),
    ];
    for (i, (name, f, hook, original)) in detours.into_iter().enumerate() {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => {
                tracing::warn!(
                    "hook: {name} at title+{:#x} not placed: {e}; the hooks after it are not placed \
                     (write-combined heap)",
                    f.rva
                );
                if i == 2 {
                    crate::pieces::wcheap_hooked(false);
                }
                return;
            }
        }
    }
    crate::pieces::wcheap_hooked(true);
    // The rings whose members are taken: without a hook its rings'
    // members are mirrored ring members, as every other ring's.
    let hooks = [
        taken_rings_made::<0> as *const () as usize,
        taken_rings_made::<1> as *const () as usize,
        taken_rings_made::<2> as *const () as usize,
        taken_rings_made::<3> as *const () as usize,
    ];
    for ((f, hook), original) in writes.taken_rings.iter().zip(hooks).zip(&TAKEN_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: a creation of taken rings at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => tracing::warn!(
                "hook: a creation of taken rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The rings whose members are buffer objects: without a hook its rings'
    // members are mirrored ring members, as every other ring's with a
    // copy-destination bind.
    let hooks = [object_rings_made::<0> as *const () as usize];
    for ((f, hook), original) in writes.object_rings.iter().zip(hooks).zip(&OBJECT_RINGS) {
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: a creation of object rings at title+{:#x} (write-combined heap)", f.rva),
            Err(e) => tracing::warn!(
                "hook: a creation of object rings at title+{:#x} not placed: {e}; its rings' members are \
                 mirrored (write-combined heap)",
                f.rva
            ),
        }
    }
    // The open-lock diagnostic's rings and its detour of the ring lock.
    #[cfg(feature = "diagnostics")]
    {
        let watched = &writes.watched_rings;
        for ((global, name), &rva) in WATCHED_RINGS.iter().zip(watched.rings) {
            global.store(base + rva, Ordering::Relaxed);
            name.store(rva, Ordering::Relaxed);
        }
        larp_hle::wcheap::watch_rings(larp_hle::wcheap::RingWatch {
            tls_index: larp_loader::title_tls_index(),
            flags_at: watched.thread_flags,
            flags_mask: watched.thread_mask,
            live_counter: base + watched.live_counter,
            snapshot_counter: base + watched.snapshot_counter,
        });
        let f = &writes.ring_lock;
        let hook = ring_locked as *const () as usize;
        // SAFETY: as above.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &RING_LOCK) } {
            Ok(()) => tracing::debug!("hook: gbuf_ring_lock_write at title+{:#x} (write-combined heap, diagnostics)", f.rva),
            Err(e) => tracing::debug!(
                "hook: gbuf_ring_lock_write at title+{:#x} not placed: {e}; the watched rings' line is empty \
                 (write-combined heap, diagnostics)",
                f.rva
            ),
        }
    }
    // The release of a buffer on borrowed memory: without it no such
    // buffer is registered (`larp_gpu::wcheap::created_borrowed`), and
    // a piece ends only when its object is made again or the allocator
    // takes its memory back (so too where a failure above left this
    // unplaced).
    let f = &writes.buffer_release;
    let hook = buffer_released as *const () as usize;
    // SAFETY: as above.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &BUFFER_RELEASE) } {
        Ok(()) => {
            larp_hle::wcheap::borrowed_releases_seen();
            tracing::debug!("hook: gbuf_release at title+{:#x} (write-combined heap; a piece's end)", f.rva);
        }
        Err(e) => tracing::warn!(
            "hook: gbuf_release at title+{:#x} not placed: {e}; no buffer on borrowed memory is registered \
             (write-combined heap), and no piece ends with its buffer object",
            f.rva
        ),
    }
}

/// The title's upscaler pick as it was, and where its caps are.
static PICK_MODE: AtomicUsize = AtomicUsize::new(0);
static UPSCALER_CAPS: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_upscaler_pick_mode() -> u32`: the function itself,
/// then where it picked the title's own upscaler (6) on a device that is
/// not a Series S, FidelityFX (7) under the same condition on the caps as
/// its Series S branch (0x40), read after the call (it fills them on first
/// use), while the settings have DLSS or FSR as the title last took them
/// (`larp_gpu::dlss` `answers`). FidelityFX is then answered by that.
/// Conversely, when the title picks 7 (Series S's `FFX_FSR4`) while neither
/// DLSS nor FSR is answering, fall back to 6 (native TAAU) so unsupported
/// Xbox FSR4 ACO shaders do not fail or stall pipeline compilation.
extern "system" fn upscaler_mode_picked() -> u32 {
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns the mode in eax.
    let original: extern "system" fn() -> u32 = unsafe { std::mem::transmute(PICK_MODE.load(Ordering::Acquire)) };
    let picked = original();
    // SAFETY: the title's global, a byte in its mapped image.
    let caps = unsafe { (UPSCALER_CAPS.load(Ordering::Relaxed) as *const u8).read_volatile() };
    let answered = if picked == 6 && caps & 0x40 != 0 && larp_hle::dlss::answers() {
        7
    } else if picked == 7 && !larp_hle::dlss::answers() {
        6
    } else {
        picked
    };
    larp_hle::dlss::mode_picked(picked, answered);
    answered
}

/// The title's viewport records, as addresses ([`camera_source`]).
static VIEWPORTS: std::sync::OnceLock<(larp_game::hooks::Viewports, usize, u32)> = std::sync::OnceLock::new();

/// The calling thread's block of the title's static thread-local data.
/// The title's code reads it as slot 0 of the thread's TLS array (it was
/// built as the process's executable); the loader maps the title as a
/// library with a TLS index of its own and redirects those loads
/// (`larp_loader::title_tls_index`), so code of ours that does what a
/// title function does takes the block from that index. Slot 0 is another
/// module's block: a write at a title offset there lands past its end, in
/// whatever the heap put behind it.
pub(crate) fn title_tls_block() -> usize {
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    let index = larp_loader::title_tls_index().unwrap_or(0) as usize;
    // SAFETY: the array has a slot for every TLS index of the process.
    unsafe { ((array + index * 8) as *const usize).read() }
}

/// The camera of the frame the calling thread draws, from the title's
/// viewport record: the one `pass_postfx_chain_q` takes its upscaler's
/// planes and field of view from, picked as it picks it (by the thread's
/// flags). For frame generation (`larp_gpu::dlssfg`), which checks it
/// against the dispatch.
fn camera() -> Option<larp_hle::dlssfg::Camera> {
    let (v, base, tls_index) = VIEWPORTS.get()?;
    let array: usize;
    // SAFETY: reads the TEB's pointer to the calling thread's TLS array.
    unsafe { std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags)) };
    if array == 0 {
        return None;
    }
    // SAFETY: the thread's TLS array and, if the thread has one, the
    // title's static block in it (the dispatch is recorded by a thread of
    // the title's); the title's globals in its mapped image, the index
    // bounded so that the record read is inside it.
    unsafe {
        let block = ((array + 8 * *tls_index as usize) as *const usize).read();
        if block == 0 {
            return None;
        }
        let flags = ((block + v.thread_flags) as *const u32).read_unaligned();
        let index = ((base + v.index[usize::from(flags & v.thread_mask != 0)]) as *const i32).read_volatile();
        if !(0..16).contains(&index) {
            return None;
        }
        let record = base + v.table + index as usize * v.record;
        let matrix = ((record + v.camera) as *const [[f32; 4]; 4]).read_volatile();
        let [near, far, fov_degrees, aspect] = ((record + v.perspective) as *const [f32; 4]).read_volatile();
        Some(larp_hle::dlssfg::Camera { matrix, near, far, fov_degrees, aspect })
    }
}

/// Gives frame generation the title's camera, if this build's viewport
/// records are known; false if not. Call before the title runs.
pub fn camera_source(blake3_hex: &str, base: usize) -> bool {
    let Some(viewports) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.viewports) else {
        return false;
    };
    let Some(tls_index) = larp_loader::title_tls_index() else {
        return false;
    };
    let _ = VIEWPORTS.set((viewports, base, tls_index));
    larp_hle::dlssfg::set_camera_source(camera);
    true
}

/// The FidelityFX object's render size as it was.
static FSR_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);

/// The frame reset's callback that sets the sizes, as it was.
static RESET_SIZES: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_reset_cb_output_render_size()`: what the settings ask
/// of the upscaler is taken (`larp_gpu::dlss` `resetting`), then the function
/// itself, which asks the upscaler's pick and render size, as does every
/// callback of the reset after it.
extern "system" fn reset_sizes() {
    larp_hle::dlss::resetting();
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was, which takes nothing and returns nothing.
    let original: extern "system" fn() = unsafe { std::mem::transmute(RESET_SIZES.load(Ordering::Acquire)) };
    original()
}

/// In place of `frame_upscaler_fsr_render_size`: the function itself, then
/// a render size of ours over its results. On a device that is not a
/// Series S the function gives the output size, which no state of the
/// title's own renders at (its own upscaler renders at 0.6667 of the output
/// on both consoles, its Series S branch here too).
/// Scaled sizes use whole 16-pixel tiles. Native DLAA uses the exact
/// output size (see `larp_gpu::dlss::render_size`).
/// Series S DLAA is gated on the confirmed render pools and output above.
/// A break at +0x2219650 can also happen at lower scales (issue #485).
extern "system" fn fsr_render_size(fsr: usize, width: *mut i32, height: *mut i32, out_width: i32, out_height: i32) -> i32 {
    type Original = extern "system" fn(usize, *mut i32, *mut i32, i32, i32) -> i32;
    // SAFETY: what the detour stored before this could be reached: the
    // function as it was.
    let original: Original = unsafe { std::mem::transmute(FSR_RENDER_SIZE.load(Ordering::Acquire)) };
    original(fsr, width, height, out_width, out_height);
    let (w, h) = larp_hle::dlss::render_size(out_width, out_height);
    // SAFETY: the two results the title's function has just written.
    unsafe {
        width.write(w);
        height.write(h);
    }
    h
}

/// Detours the title's upscaler pick in the image at `base` so that the
/// FidelityFX path is taken (`LARP_UPSCALER`), and that path's render size;
/// false if not placed, which leaves the pick as it was. Call before the
/// title runs.
pub fn upscaler_mode(base: usize, mode: &larp_game::hooks::UpscalerMode) -> bool {
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    // The render size first: the path is not taken without it.
    let f = &mode.render_size;
    let entry = fsr_render_size as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &FSR_RENDER_SIZE) } {
        Ok(()) => tracing::debug!(
            "hook: frame_upscaler_fsr_render_size at title+{:#x} (LARP_UPSCALER): the settings' part of the output size",
            f.rva
        ),
        Err(e) => {
            println!("dlss           not used: frame_upscaler_fsr_render_size at title+{:#x} not placed: {e}", f.rva);
            larp_hle::dlss::not_used("a hook of the title's upscaler was not placed");
            return false;
        }
    }
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => {
            tracing::debug!(
                "hook: frame_upscaler_pick_mode at title+{:#x} (LARP_UPSCALER): the FidelityFX path, answered by DLSS or FSR",
                f.rva
            );
            // The frame reset last: a change of the settings while the
            // title runs needs it, the start does not.
            let f = &mode.reset_sizes;
            let entry = reset_sizes as *const () as usize;
            // SAFETY: as above.
            match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &RESET_SIZES) } {
                Ok(()) => {
                    larp_hle::dlss::reset_hooked(base + mode.reset_request);
                    tracing::debug!(
                        "hook: frame_reset_cb_output_render_size at title+{:#x} (LARP_UPSCALER): the settings' \
                         upscaler and render size taken at the title's frame reset",
                        f.rva
                    );
                }
                Err(e) => tracing::warn!(
                    "upscaler: frame_reset_cb_output_render_size at title+{:#x} not placed: {e}; a change of upscaler \
                     or its render size waits for the next start",
                    f.rva
                ),
            }
            true
        }
        Err(e) => {
            println!("dlss           not used: frame_upscaler_pick_mode at title+{:#x} not placed: {e}", f.rva);
            larp_hle::dlss::not_used("a hook of the title's upscaler was not placed");
            false
        }
    }
}

/// Detours `frame_upscaler_pick_mode` alone when neither DLSS nor FSR is
/// active, so Series S (`FFX_FSR4`) falls back cleanly to the title's native
/// TAAU (6).
pub fn upscaler_fallback(base: usize, mode: &larp_game::hooks::UpscalerMode) {
    UPSCALER_CAPS.store(base + mode.caps, Ordering::Relaxed);
    let f = &mode.pick;
    let entry = upscaler_mode_picked as *const () as usize;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, entry, &PICK_MODE) } {
        Ok(()) => tracing::debug!(
            "hook: frame_upscaler_pick_mode at title+{:#x} (Series S TAAU fallback)",
            f.rva
        ),
        Err(e) => tracing::warn!(
            "upscaler: frame_upscaler_pick_mode at title+{:#x} not placed: {e}",
            f.rva
        ),
    }
}

/// `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` as they were.
static BVH_ALLOC: AtomicUsize = AtomicUsize::new(0);
static BVH_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer's card address
/// (`larp_gpu::bvh::structure_block`), or what the function as it was makes, a block of the
/// write-combined heap.
extern "system" fn bvh_alloc(size: u64) -> u64 {
    larp_hle::bvh::structure_block(size, |size| {
        // SAFETY: the function as it was, which takes the size and returns the address.
        let original: extern "system" fn(u64) -> u64 =
            unsafe { std::mem::transmute(BVH_ALLOC.load(Ordering::Acquire)) };
        original(size)
    })
}

/// In place of `xmem_free_bvh(memory)`: the layer ends what it holds at the address
/// (`larp_gpu::bvh::structure_freed`), then the function as it was gives the memory back
/// unless it was a buffer of the layer's. The function returns nothing (it ends in jumps to
/// the two frees, or returns what a test left in `rax`; the callers read in the database call
/// it for nothing back), so 0 stands for it when it does not run.
extern "system" fn bvh_freed(memory: u64) -> u64 {
    if !larp_hle::bvh::structure_freed(memory) {
        return 0;
    }
    // SAFETY: the function as it was, which takes the address; its `rax` is passed back.
    let original: extern "system" fn(u64) -> u64 = unsafe { std::mem::transmute(BVH_FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Detours `xmem_alloc_wc_256_or_break` and `xmem_free_bvh` in the image at `base`, both or
/// neither (both entries compared first), and gives `larp_gpu::bvh` the structure arena's
/// global and the allocation-failure counts. True when both are in place: only then may the
/// builder's imports be hooked (`run.rs` `bvh_builder`), so that the title's structure memory
/// is the layer's buffers exactly when the layer builds the title's structures. Until the
/// imports are hooked the detours run the functions as they were. Call before the title runs.
pub fn bvh_memory(blake3_hex: &str, base: usize) -> bool {
    let hooks = larp_game::hooks::hooks(blake3_hex);
    let (Some(alloc), Some(free), Some(arena)) =
        (hooks.and_then(|h| h.bvh_alloc), hooks.and_then(|h| h.bvh_free), hooks.and_then(|h| h.bvh_arena))
    else {
        tracing::warn!("hook: none for this build (xmem_alloc_wc_256_or_break, xmem_free_bvh, g_mem_bvh_arena_q)");
        return false;
    };
    // SAFETY: the image is mapped at `base`; each entry's bytes are read.
    let differs = [("xmem_alloc_wc_256_or_break", alloc), ("xmem_free_bvh", free)]
        .into_iter()
        .find(|(_, f)| unsafe { std::slice::from_raw_parts((base + f.rva) as *const u8, f.entry.len()) } != f.entry);
    if let Some((name, f)) = differs {
        tracing::warn!("hook: {name} at title+{:#x} is not the code the table names", f.rva);
        return false;
    }
    larp_hle::bvh::arena_at(base + arena, hooks.and_then(|h| h.bvh_alloc_fail).map(|rva| base + rva));
    let placed = [
        ("xmem_alloc_wc_256_or_break", alloc, bvh_alloc as *const () as usize, &BVH_ALLOC),
        ("xmem_free_bvh", free, bvh_freed as *const () as usize, &BVH_FREE),
    ];
    for (name, f, hook, original) in placed {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry
        // compared above, and no title code runs yet. A detour placed before the other fails
        // runs the function as it was until the imports are hooked, which they then are not.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (host ray tracing)", f.rva),
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                return false;
            }
        }
    }
    true
}

/// `desc_view_pool_free` as it was.
static VIEW_POOL_FREE: AtomicUsize = AtomicUsize::new(0);

/// In place of `desc_view_pool_free(slot)`: the layer is told that the
/// slot is no texture's any more; the slot's record is made to read as no
/// view and the slot is held back from the title's pool until no list in
/// flight can name it, when the function as it was pushes it
/// (`larp_gpu::slotfree`); then the layer is told that the slot holds no
/// view (`larp_gpu::descriptor`). The function's `rax` was its
/// compare-and-exchange's leftover, which no caller reads:
/// `desc_view_free_slot` and `gbuf_release_parts` return nothing, and
/// `desc_view_free_slot_nocheck` leaves `rax` as it came when the view has
/// no slot.
extern "system" fn view_pool_freed(slot: u64) -> u64 {
    larp_hle::view_slot_freeing(slot);
    larp_hle::slotfree::defer(slot);
    larp_hle::view_slot_freed(slot);
    0
}

/// Detours `desc_view_pool_free` in the image at `base`, if it is a build
/// we have it for: a view slot the title frees is told to the layer, which
/// no device call does. Call before the title runs.
pub fn view_pool_free(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "a freed view slot is found by the sweep of the buffer views picked by index";
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.view_pool_free) else {
        tracing::warn!("hook: none for this build (desc_view_pool_free): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, view_pool_freed as *const () as usize, &VIEW_POOL_FREE) } {
        Ok(()) => {
            larp_hle::slotfree::placed(VIEW_POOL_FREE.load(Ordering::Acquire));
            tracing::debug!("hook: desc_view_pool_free at title+{:#x} (freed view slots, held back from the pool)", f.rva);
        }
        Err(e) => tracing::warn!("hook: desc_view_pool_free at title+{:#x} not placed: {e}; {WITHOUT}", f.rva),
    }
}

static BUDGET_FIT_ORIG: AtomicUsize = AtomicUsize::new(0);
static BUDGET_FIT_STATE: std::sync::OnceLock<BudgetFitState> = std::sync::OnceLock::new();
/// 0 = off, 1 = peds only (`ttdb/peds/*.ttpf`), 2 = all owners, 3 = desired_band==3.
static BUDGET_FIT_MODE: AtomicUsize = AtomicUsize::new(0);
/// Maximum mip band cap (1..=3) allowed for non-ped world textures in mode=peds.
static WORLD_MAX_CAP: AtomicUsize = AtomicUsize::new(3);
static BUDGET_FIT_LOG_STATE: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
static BUDGET_FIT_TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct BudgetFitState {
    base: usize,
    fit: larp_game::hooks::MipBudgetFit,
    used: usize,
    budget: usize,
    starved: usize,
}

/// JOAAT path hashes of all character/ped/skin/decoration `.ttpf` archives.
const PED_TTPF_HASHES: [u32; 11] = [
    0x88dc_8132, // platform:/ttdb/peds/decorations_0_3.ttpf
    0xee05_3590, // platform:/ttdb/peds/decorations_1_3.ttpf
    0x37c7_09bf, // platform:/ttdb/peds/decorations_2_3.ttpf
    0xe225_2650, // platform:/ttdb/peds/decorations_3_3.ttpf
    0x4054_13f2, // platform:/ttdb/peds/ttdb_peds_0_3.ttpf
    0x5d03_373b, // platform:/ttdb/peds/ttdb_peds_1_3.ttpf
    0xf64c_b6df, // platform:/ttdb/peds/ttdb_peds_2_3.ttpf
    0xdd8f_bf3f, // platform:/ttdb/peds/ttdb_peds_3_3.ttpf
    0x8204_0f10, // platform:/ttdb/peds/peds_loose.ttpf
    0x23e7_f3fe, // platform:/ttdb/peds/ttdb_peds.ttpf
    0xff0a_e9e3, // pack:/core_restofworld/data/ttdb/peds/ttdb_peds.ttpf
];

#[inline]
unsafe fn owner_is_ped(
    state: &BudgetFitState,
    nodes: usize,
    entries: usize,
    owner: *const u8,
) -> bool {
    unsafe {
        let mut rec_id = (owner.add(0x8) as *const u32).read() & 0x3_FFFF;
        if rec_id == 0 || nodes == 0 || entries == 0 {
            return false;
        }
        for _ in 0..2 {
            let node = nodes + (rec_id as usize - 1) * 48;
            let slot_id = *((node + 0x26) as *const u16) as usize;
            if slot_id != 0 {
                let tex_key = *((entries + (slot_id - 1) * 16 + 4) as *const u32);
                let table_idx = ((tex_key >> 15) & 0xFF) as usize;
                let elem_idx = (tex_key & 0x7FFF) as usize;
                let texinfo_arr = *((state.base + state.fit.texinfo_tables + table_idx * 8) as *const usize);
                if texinfo_arr != 0 {
                    let texinfo = texinfo_arr + elem_idx * 8;
                    let file_idx = *((texinfo + 4) as *const u8) as usize;
                    let file = *((state.base + state.fit.archive_files + file_idx * 8) as *const usize);
                    if file != 0 {
                        let path_hash = *((file + 36) as *const u32);
                        return PED_TTPF_HASHES.contains(&path_hash);
                    }
                }
            }
            let lo = *((node + 0x20) as *const u16) as u32;
            let hi = (*((node + 0x24) as *const u8) as u32) & 0x3;
            rec_id = (hi << 16) | lo;
            if rec_id == 0 {
                break;
            }
        }
        false
    }
}

static WORLD_CAP_HOLD: std::sync::OnceLock<Box<[std::sync::atomic::AtomicU64]>> = std::sync::OnceLock::new();
static HYSTERESIS_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static LAST_UPGRADE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_DOWNGRADE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const HYSTERESIS_MS: u64 = 1_200;
const UPGRADE_INTERVAL_MS: u64 = 32;
const UPGRADE_BURST_HEADROOM: u32 = 12;
const UPGRADE_BURST_TIGHT: u32 = 4;
const DOWNGRADE_INTERVAL_MS: u64 = 32;
const DOWNGRADE_BURST: u32 = 4;

fn world_cap_table() -> &'static [std::sync::atomic::AtomicU64] {
    WORLD_CAP_HOLD.get_or_init(|| {
        (0..65536).map(|_| std::sync::atomic::AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice()
    })
}

fn hysteresis_now_ms() -> u64 {
    let epoch = HYSTERESIS_EPOCH.get_or_init(std::time::Instant::now);
    epoch.elapsed().as_millis() as u64 + 1
}

#[inline]
unsafe fn write_cap(cap_byte: *mut u8, old: u8, cap: u64) -> u8 {
    let next = (old & 0xF1) | ((cap as u8) << 1);
    unsafe { cap_byte.write(next) };
    next
}

/// Post-hook of `tex_stream_budget_fit` (`MipCounts::budget_fit`):
/// keeps character/ped texture owners at full mip 0 (`cap = 3`) while pacing
/// non-ped world texture mip transitions and capping world mips under VRAM pressure.
extern "system" fn budget_fit_hook(ctx: usize) -> u64 {
    let original: extern "system" fn(usize) -> u64 =
        unsafe { std::mem::transmute(BUDGET_FIT_ORIG.load(Ordering::Acquire)) };
    let ret = original(ctx);
    let mode = BUDGET_FIT_MODE.load(Ordering::Relaxed);
    if let Some(state) = BUDGET_FIT_STATE.get().filter(|_| mode != 0) {
        let do_log = BUDGET_FIT_TRACE.load(Ordering::Relaxed)
            && BUDGET_FIT_LOG_STATE
                .try_lock()
                .ok()
                .is_some_and(|mut g| {
                    if g.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) {
                        false
                    } else {
                        *g = Some(std::time::Instant::now());
                        true
                    }
                });
        unsafe {
            let base = state.base;
            let count = *((base + state.fit.owner_count) as *const u32) as usize;
            let order = *((base + state.fit.owner_order) as *const *const u32);
            let owners = *((base + state.fit.owners) as *const *mut u8);
            let nodes = *((base + state.fit.owner_nodes) as *const usize);
            let entries = *((base + state.fit.owner_entries) as *const usize);
            if !order.is_null() && !owners.is_null() && count > 0 {
                let used = *((base + state.used) as *const u64);
                let budget = *((base + state.budget) as *const u64);
                let starved = *((base + state.starved) as *const u8) != 0;
                let vram_pressure = larp_hle::cardmem::pressure_level() >= 1;
                let pool_active = used >= (1024 << 20);
                let has_headroom = !starved && !vram_pressure && used.saturating_add(128 << 20) < budget;
                let now_ms = hysteresis_now_ms();
                let table = world_cap_table();
                let mut protected = 0u32;
                let mut restored = 0u32;
                let mut clamped = 0u32;
                let elapsed_up = now_ms.saturating_sub(LAST_UPGRADE_MS.load(Ordering::Relaxed));
                let mut upgrades_left = if !starved && !vram_pressure && elapsed_up >= UPGRADE_INTERVAL_MS {
                    if has_headroom { UPGRADE_BURST_HEADROOM } else { UPGRADE_BURST_TIGHT }
                } else {
                    0
                };
                let mut did_upgrade = false;
                let elapsed_down = now_ms.saturating_sub(LAST_DOWNGRADE_MS.load(Ordering::Relaxed));
                let near_full = vram_pressure || used.saturating_add(160 << 20) >= budget;
                let mut downgrades_left = if elapsed_down >= DOWNGRADE_INTERVAL_MS {
                    if starved {
                        DOWNGRADE_BURST * 6
                    } else if near_full {
                        DOWNGRADE_BURST * 2
                    } else {
                        DOWNGRADE_BURST
                    }
                } else {
                    0
                };
                let base_world_cap = (WORLD_MAX_CAP.load(Ordering::Relaxed) as u64).clamp(1, 3);
                let world_max_cap = if vram_pressure { base_world_cap.min(2) } else { base_world_cap };
                let mut did_downgrade = false;
                for idx in 0..count {
                    let id = (order.add(idx).read() & 0xFFFF) as usize;
                    if id == 0 {
                        continue;
                    }
                    let owner = owners.add((id - 1) * 16);
                    let desired_band = ((owner.add(0xD).read() >> 1) & 7) as u64;
                    let keep = match mode {
                        1 => owner_is_ped(state, nodes, entries, owner),
                        2 => true,
                        3 => desired_band >= 3,
                        _ => false,
                    };
                    let cap_byte = owner.add(0xE);
                    let mut old = cap_byte.read();
                    let mut cur_cap = ((old >> 1) & 7) as u64;
                    if keep {
                        protected += 1;
                        if cur_cap != 3 {
                            write_cap(cap_byte, old, 3);
                            restored += 1;
                        }
                    } else if mode == 1 {
                        if cur_cap > world_max_cap {
                            old = write_cap(cap_byte, old, world_max_cap);
                            cur_cap = world_max_cap;
                        }
                        if pool_active && id < table.len() {
                            let slot = &table[id];
                            let prev = slot.load(Ordering::Relaxed);
                            let prev_ms = prev >> 3;
                            let prev_enc = prev & 7;
                            let prev_cap = prev_enc.saturating_sub(1).min(world_max_cap);
                            let held_cap = if prev_enc == 0 { world_max_cap } else { prev_cap };
                            if cur_cap < held_cap {
                                if downgrades_left > 0 {
                                    downgrades_left -= 1;
                                    did_downgrade = true;
                                    slot.store((now_ms << 3) | (cur_cap + 1), Ordering::Relaxed);
                                } else {
                                    write_cap(cap_byte, old, held_cap);
                                    clamped += 1;
                                }
                            } else if cur_cap < world_max_cap && cur_cap == held_cap {
                                slot.store((now_ms << 3) | (cur_cap + 1), Ordering::Relaxed);
                            } else if cur_cap < world_max_cap || prev_enc != 0 {
                                let urgent_closeup = !starved && desired_band >= 3 && prev_cap == 0;
                                if !urgent_closeup
                                    && (upgrades_left == 0 || now_ms.saturating_sub(prev_ms) < HYSTERESIS_MS)
                                {
                                    write_cap(cap_byte, old, prev_cap);
                                    clamped += 1;
                                } else {
                                    if upgrades_left > 0 {
                                        upgrades_left -= 1;
                                        did_upgrade = true;
                                    }
                                    let next_slot = if cur_cap < world_max_cap {
                                        (now_ms << 3) | (cur_cap + 1)
                                    } else {
                                        0
                                    };
                                    slot.store(next_slot, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
                if did_upgrade {
                    LAST_UPGRADE_MS.store(now_ms, Ordering::Relaxed);
                }
                if did_downgrade {
                    LAST_DOWNGRADE_MS.store(now_ms, Ordering::Relaxed);
                }
                if do_log {
                    tracing::info!(
                        "mip cap fix: owners={count} ped_prot={protected} restored={restored} hyst_clamped={clamped} pool={:.1}/{:.1}MB starved={}",
                        used as f64 / 1048576.0,
                        budget as f64 / 1048576.0,
                        u8::from(starved),
                    );
                }
            }
        }
    }
    ret
}

fn parse_mip_cap_mode(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        Some("peds") => 1,
        Some("all") => 2,
        Some("band3") => 3,
        _ => 0,
    }
}

fn parse_world_max_cap(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(3, |v| v.clamp(1, 3))
}

/// Detours `tex_stream_budget_fit` on builds we have `MipCounts::budget_fit` for when
/// `LARP_MIP_CAP_MODE=peds|all|band3` is set (off by default unless requested).
pub fn mip_budget_cap_fix(blake3_hex: &str, base: usize) {
    let mode_str = std::env::var("LARP_MIP_CAP_MODE").ok();
    let mode = parse_mip_cap_mode(mode_str.as_deref());
    if mode == 0 {
        return;
    }
    let Some(m) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.mip_counts) else {
        return;
    };
    let Some(fit) = m.budget_fit else {
        return;
    };
    let world_max_cap = parse_world_max_cap(std::env::var("LARP_WORLD_MAX_CAP").ok().as_deref());
    let _ = BUDGET_FIT_STATE.set(BudgetFitState {
        base,
        fit,
        used: m.used,
        budget: m.budget,
        starved: m.starved,
    });
    BUDGET_FIT_MODE.store(mode, Ordering::Release);
    WORLD_MAX_CAP.store(world_max_cap, Ordering::Release);
    BUDGET_FIT_TRACE.store(std::env::var_os("LARP_TRACE_MIPS").is_some(), Ordering::Release);
    match unsafe {
        larp_loader::detour(
            base + fit.fit.rva,
            fit.fit.entry,
            fit.fit.rip_relative,
            budget_fit_hook as *const () as usize,
            &BUDGET_FIT_ORIG,
        )
    } {
        Ok(()) => tracing::info!(
            "mip cap fix: hooked tex_stream_budget_fit at title+{:#x} (mode={}, world_max_cap={world_max_cap})",
            fit.fit.rva,
            mode_str.as_deref().unwrap_or("peds")
        ),
        Err(e) => tracing::warn!("mip cap fix: tex_stream_budget_fit detour failed: {e}"),
    }
}

/// In place of `tex_stream_band_from_thresholds(d2, thresholds, n, scale)`:
/// the title's band (`larp_game::hooks` `Hooks::stream_band` has its
/// rule), less the levels the texture detail or the streaming pressure asks
/// for (`larp_hle::cardmem::band_drop`), at least 0.
///
/// The title asks for a texture's levels by band, one mip level a band, 3
/// the finest, from its distance against thresholds four times apart (two
/// times in distance). So every band less k is every streamed texture asked
/// for k levels coarser at every distance: the finest k levels of those
/// near the camera, and as far out as their bands reach. Scaling the
/// thresholds instead (the title's free-memory scale, the view's scale
/// terms) moves the bands outward but leaves the nearest textures whole, and
/// misses paths that build thresholds without that term or shrinks the
/// range of entities streamed at all. The title drops the
/// levels through its own jobs and sets its own views; a texture whose
/// class has fewer levels is capped by the title after this, as before.
extern "system" fn stream_band(d2: f32, thresholds: *const f32, n: u32, scale: f32) -> u32 {
    let x = d2 * scale;
    // With none the title reads nothing (the pointer need not be one).
    let i = if n == 0 {
        0
    } else {
        // SAFETY: the title's `n` thresholds, as the function it replaces
        // reads them.
        let thresholds = unsafe { std::slice::from_raw_parts(thresholds, n as usize) };
        thresholds.iter().position(|&t| t > x).unwrap_or(n as usize)
    };
    let band = 3u32.saturating_sub(i as u32);
    // The player's texture detail, or the streaming pressure's thinning by
    // distance where that asks for more (`larp_hle::cardmem::band_drop`).
    band.saturating_sub(larp_hle::cardmem::band_drop(band))
}

/// Replaces the title's band choice of streamed textures in the image at
/// `base` ([`stream_band`]), if it is a build we have it for: the texture
/// detail of the menu then takes effect. Call before the title runs.
pub fn stream_band_choice(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the texture detail option does nothing";
    let Some(f) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.stream_band) else {
        tracing::warn!("hook: none for this build (tex_stream_band_from_thresholds): {WITHOUT}");
        return;
    };
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, its entry compared by
    // the call; the replacement has the function's signature and no title code runs yet.
    match unsafe { larp_loader::replace(base + f.rva, f.entry, stream_band as *const () as usize) } {
        Ok(()) => {
            larp_hle::cardmem::texture_drop_placed();
            tracing::debug!("hook: tex_stream_band_from_thresholds at title+{:#x} replaced (texture detail)", f.rva);
        }
        Err(e) => tracing::warn!("hook: tex_stream_band_from_thresholds at title+{:#x} not replaced: {e}; {WITHOUT}", f.rva),
    }
}

/// `frame_settings_mgr_apply` and `frame_settings_mgr_update` as they were.
static SETTINGS_APPLY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static SETTINGS_UPDATE: AtomicUsize = AtomicUsize::new(0);
/// `frame_settings_mgr_needs_update` as it was.
static SETTINGS_ASK: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_settings_mgr_apply(manager, settings, flag)`: the
/// layer's settings go into the block (`larp_hle::settings`), then the
/// function applies it. Every reader of the settings reads them from the
/// block this makes current.
extern "system" fn settings_applied(manager: usize, settings: usize, flag: u32) -> u64 {
    // SAFETY: the title's settings block, 0x6F8 bytes, which it is about to
    // read whole on this thread.
    unsafe { larp_hle::settings::applying(settings as *mut u8) };
    // SAFETY: the function as it was, with its own arguments.
    let original: extern "system" fn(usize, usize, u32) -> u64 =
        unsafe { std::mem::transmute(SETTINGS_APPLY.load(Ordering::Acquire)) };
    original(manager, settings, flag)
}

/// In place of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted (`larp_hle::settings`). The function takes its one
/// argument in rcx and returns in al.
#[cfg(feature = "diagnostics")]
extern "system" fn settings_updated(manager: usize) -> u64 {
    // SAFETY: the title's settings manager.
    unsafe { larp_hle::settings::updating(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_UPDATE.load(Ordering::Acquire)) };
    original(manager)
}

/// In place of `frame_settings_mgr_needs_update(manager)`, the condition
/// of the update's node: a change of the layer's settings that takes
/// effect in this run goes to the manager's set first
/// (`larp_hle::settings::asking`), then the condition answers with what
/// the set left pending. One argument in rcx; `al` returned.
extern "system" fn settings_asked(manager: usize) -> u64 {
    // SAFETY: the title's settings manager, at the entry of its update's
    // condition.
    unsafe { larp_hle::settings::asking(manager) };
    // SAFETY: the function as it was, with its argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(SETTINGS_ASK.load(Ordering::Acquire)) };
    original(manager)
}

/// `pass_rain_collision_render_prepare_q` as it was.
static RAIN_PREPARE: AtomicUsize = AtomicUsize::new(0);

/// In place of `pass_rain_collision_render_prepare_q(phase)`: the function
/// copies the phase's view for its depth draws, then the layer copies the
/// height range that goes with that view (`larp_hle::rainrange`).
extern "system" fn rain_collision_prepared(phase: usize) -> u64 {
    // SAFETY: the function as it was, with its own argument.
    let original: extern "system" fn(usize) -> u64 = unsafe { std::mem::transmute(RAIN_PREPARE.load(Ordering::Acquire)) };
    let result = original(phase);
    // SAFETY: the rain collision phase object, whose prepare this is.
    unsafe { larp_hle::rainrange::prepared(phase) };
    result
}

/// In place of `pass_rain_collision_phase_get()` at the height map build's
/// two calls: the load after each reads the copy's top or bottom.
extern "system" fn rain_height_range_read() -> usize {
    larp_hle::rainrange::read()
}

/// Detours the rain collision phase's prepare and retargets the height
/// map build's two reads of the phase's height range in the image at
/// `base`, if it is a build we have them for: the build then turns a
/// frame's depth into heights with the range that depth was drawn with,
/// not with what the next tick has made of it (`larp_hle::rainrange`).
/// Call before the title runs.
pub fn rain_height_range(blake3_hex: &str, base: usize) {
    const WITHOUT: &str = "the height map's build reads the range as the tick leaves it (heights off for a frame when it changes)";
    let Some(r) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.rain_height_range.as_ref()) else {
        tracing::warn!("hook: none for this build (rain height range): {WITHOUT}");
        return;
    };
    for site in &r.reads {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`.
        if unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) } != site.bytes {
            tracing::warn!("hook: the height map build's call at title+{:#x} is not the code the table names: {WITHOUT}", site.rva);
            return;
        }
    }
    larp_hle::rainrange::hooked(r);
    let f = &r.prepare;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, rain_collision_prepared as *const () as usize, &RAIN_PREPARE)
    } {
        Ok(()) => tracing::debug!("hook: pass_rain_collision_render_prepare_q at title+{:#x} (the height range copied with the view)", f.rva),
        Err(e) => {
            tracing::warn!("hook: pass_rain_collision_render_prepare_q at title+{:#x} not placed: {e}; {WITHOUT}", f.rva);
            return;
        }
    }
    for site in &r.reads {
        // SAFETY: a direct call of this exact image, compared above; the hook has the called
        // function's signature; no title code runs yet.
        match unsafe { larp_loader::call_site(base + site.rva, &site.bytes, rain_height_range_read as *const () as usize) } {
            Ok(()) => tracing::debug!("hook: the height map build's call at title+{:#x} reads the copied height range", site.rva),
            Err(e) => panic!(
                "the height map build's call at title+{:#x} not changed after it was compared: {e}; its two reads would \
                 be of different ranges",
                site.rva
            ),
        }
    }
}

/// Detours the title's settings apply and its settings manager's update
/// in the image at `base`, if it is a build we have them for: the layer's
/// settings (the settings file and the menu, `larp_hle::settings`,
/// among them the frame-rate cap of `LARP_FRAME_RATE`) reach the title
/// at its own points. Call before the title runs, after the settings are
/// loaded.
pub fn settings(blake3_hex: &str, base: usize) {
    let Some(m) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.settings.as_ref()) else {
        tracing::warn!("hook: none for this build (frame_settings_mgr_apply): the title's settings are not changed");
        return;
    };
    let f = &m.apply;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_applied as *const () as usize, &SETTINGS_APPLY)
    } {
        Ok(()) => tracing::debug!("hook: frame_settings_mgr_apply at title+{:#x} (settings)", f.rva),
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_apply at title+{:#x} not placed: {e}; the title's settings are not changed", f.rva);
            return;
        }
    }
    let f = &m.needs_update;
    // SAFETY: as above.
    let live = match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_asked as *const () as usize, &SETTINGS_ASK)
    } {
        Ok(()) => {
            tracing::debug!("hook: frame_settings_mgr_needs_update at title+{:#x} (settings changed while the title runs)", f.rva);
            true
        }
        Err(e) => {
            tracing::warn!("settings: frame_settings_mgr_needs_update at title+{:#x} not placed: {e}; every change waits for the next start", f.rva);
            false
        }
    };
    #[cfg(feature = "diagnostics")]
    {
        let f = &m.update;
        // SAFETY: as above.
        match unsafe {
            larp_loader::detour(base + f.rva, f.entry, f.rip_relative, settings_updated as *const () as usize, &SETTINGS_UPDATE)
        } {
            Ok(()) => tracing::debug!("hook: frame_settings_mgr_update at title+{:#x} (counted)", f.rva),
            Err(e) => tracing::debug!("settings: frame_settings_mgr_update at title+{:#x} not placed: {e}; its calls are not counted", f.rva),
        }
    }
    larp_hle::settings::hooked(m, live);
}

/// Leaves out the darker vignette when aiming or moving fast in the image at `base` when the
/// `aim_vignette` option asks (`larp_game::hooks::AimVignette`), if it is a build we have it
/// for: the `jne rel8` ahead of each of the exposure spot meter's two blocks becomes a
/// `jmp rel8`. Both guards are compared before either is written. Call before the title runs.
///
/// From Darner's vi_patch (crates/darner-loader/src/vi_patch.rs, GPL-3.0, TrustNo1,
/// git.gtahub.st/trustno1/Darner, release v2026.12.04.01), one of ZiZc3's VI-Patch effects.
pub fn aim_vignette(blake3_hex: &str, base: usize) {
    use larp_game::settings::ScreenEffect;
    if larp_hle::settings::screen_effect_kept(ScreenEffect::AimVignette) {
        return;
    }
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.aim_vignette.as_ref()) else {
        tracing::warn!("hook: none for this build (aim and speed vignette): the aim_vignette option does nothing");
        return;
    };
    for (rva, bytes) in p.guards {
        // SAFETY: the table is for this exact image (its hash), mapped at `base`; a read of
        // its code.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) };
        if found != bytes {
            tracing::warn!(
                "hook: aim and speed vignette not left out: title+{rva:#x} is {found:02x?}, expected {bytes:02x?}"
            );
            return;
        }
    }
    let [aim, fast] = p.jumps();
    let [(_, a), (_, f)] = p.guards;
    let jne = |g: &[u8]| [g[g.len() - 2], g[g.len() - 1]];
    let jmp = |g: &[u8]| [0xEB, g[g.len() - 1]];
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, both guards
    // compared above, and no title code runs yet; each write is a whole `jne rel8` made a
    // `jmp rel8` with the same displacement, and the second's failure puts the first back.
    let done = unsafe {
        larp_loader::patch(base + aim, &jne(a), &jmp(a)).and_then(|()| {
            larp_loader::patch(base + fast, &jne(f), &jmp(f)).inspect_err(|_| {
                let _ = larp_loader::patch(base + aim, &jmp(a), &jne(a));
            })
        })
    };
    match done {
        Ok(()) => tracing::info!(
            "hook: aim and speed vignette left out (aim_vignette): jne -> jmp at title+{aim:#x} and title+{fast:#x}"
        ),
        Err(e) => tracing::warn!("hook: aim and speed vignette not left out: {e}"),
    }
}

/// The title's camera selector as it was, the accessor of the object that
/// holds the view mode, and the mode's offset in it
/// (`larp_game::hooks::FirstPerson`).
static FIRST_PERSON_SELECT: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_STATE: AtomicUsize = AtomicUsize::new(0);
static FIRST_PERSON_MODE_AT: AtomicUsize = AtomicUsize::new(0);

/// At the entry of the title's camera selector, on its camera thread: the
/// view mode is held at first person or given back
/// (`larp_hle::firstperson`).
extern "C" fn first_person_selecting() {
    // SAFETY: the title's own accessor, which takes no arguments, called on the camera thread
    // as the title calls it.
    let state = unsafe { std::mem::transmute::<usize, extern "C" fn() -> usize>(FIRST_PERSON_STATE.load(Ordering::Acquire)) }();
    if state != 0 {
        // SAFETY: the live object whose view mode the title's own test reads.
        unsafe { larp_hle::firstperson::selecting((state + FIRST_PERSON_MODE_AT.load(Ordering::Acquire)) as *mut u32) };
    }
}

/// In place of the camera selector, whose arguments are not known: the
/// flags and every register a caller may pass something in are kept over
/// [`first_person_selecting`] (called with its shadow space, the stack on
/// 16 bytes), then the selector as it was runs with them.
#[unsafe(naked)]
extern "C" fn first_person_select() {
    core::arch::naked_asm!(
        "pushfq",
        "push rax",
        "push rcx",
        "push rdx",
        "push r8",
        "push r9",
        "push r10",
        "push r11",
        "sub rsp, 0x88",
        "movups [rsp + 0x20], xmm0",
        "movups [rsp + 0x30], xmm1",
        "movups [rsp + 0x40], xmm2",
        "movups [rsp + 0x50], xmm3",
        "movups [rsp + 0x60], xmm4",
        "movups [rsp + 0x70], xmm5",
        "call {selecting}",
        "movups xmm0, [rsp + 0x20]",
        "movups xmm1, [rsp + 0x30]",
        "movups xmm2, [rsp + 0x40]",
        "movups xmm3, [rsp + 0x50]",
        "movups xmm4, [rsp + 0x60]",
        "movups xmm5, [rsp + 0x70]",
        "add rsp, 0x88",
        "pop r11",
        "pop r10",
        "pop r9",
        "pop r8",
        "pop rdx",
        "pop rcx",
        "pop rax",
        "popfq",
        "jmp qword ptr [rip + {original}]",
        selecting = sym first_person_selecting,
        original = sym FIRST_PERSON_SELECT,
    )
}

/// Detours the title's camera selector in the image at `base`, if it is a
/// build we have it for: the `first_person` option (the settings file, the
/// menu's row, F7) then switches the title's first-person view. Call
/// before the title runs.
pub fn first_person(blake3_hex: &str, base: usize) {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.first_person.as_ref()) else {
        tracing::warn!("hook: none for this build (camera selector): the first-person option does nothing");
        return;
    };
    FIRST_PERSON_STATE.store(base + p.view_state, Ordering::Release);
    FIRST_PERSON_MODE_AT.store(p.view_mode_at, Ordering::Release);
    let f = &p.select;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet; the hook keeps the selector's registers and stack.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, first_person_select as *const () as usize, &FIRST_PERSON_SELECT)
    } {
        Ok(()) => {
            tracing::debug!("hook: the camera selector at title+{:#x} (first-person view, F7 or the menu)", f.rva);
            // SAFETY: same idle, hash-identified image as the selector above.
            unsafe { crate::first_person_fov::install(blake3_hex, base) };
        }
        Err(e) => tracing::warn!("hook: the camera selector at title+{:#x} not placed: {e}; the first-person option does nothing", f.rva),
    }
}

/// From SAS CNF LARP LAUNCHER 1.4.2 (SASKOMANDO, GPL-3.0, 3c3ed03; via larpcity/larp #3362):
/// removes the title's limit on the camera's turn between two frames, which
/// made the motion vectors of fast turns far too short (`LARP_TURN_LIMIT=1`
/// leaves the clamp in place). Call before the title runs.
pub fn turn_limit(blake3_hex: &str, base: usize) {
    let Some(l) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.turn_limit) else {
        tracing::warn!("hook: none for this build (turn limit): the motion vectors of fast turns stay short");
        return;
    };
    if larp_core::switch::on("LARP_TURN_LIMIT") {
        tracing::info!("hook: the title's limit on the camera's turn between frames is left (LARP_TURN_LIMIT)");
        return;
    }
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title
    // code runs yet; the bytes are checked before they are changed.
    match unsafe { larp_loader::patch(base + l.rva, l.old, l.new) } {
        Ok(()) => tracing::info!("hook: motion vectors follow the camera through fast turns (title+{:#x})", l.rva),
        Err(e) => tracing::warn!(
            "hook: the turn limit at title+{:#x} not patched: {e}; the motion vectors of fast turns stay short",
            l.rva
        ),
    }
}

/// Mip streaming's decisions as they were. Eligibility is shared with the
/// adaptive limits hook. Diagnostics also follow add entry, lower caps,
/// records' expiry, handle release, record init, owner band (the swap-in's
/// count is taken by its replacement, `crate::mips`).
static MIP_COUNTS: [AtomicUsize; 7] = [const { AtomicUsize::new(0) }; 7];

/// # Safety
/// Slot `i` of [`MIP_COUNTS`] holds the function as it was, of type `F`.
unsafe fn mip_original<F: Copy>(i: usize) -> F {
    let at = MIP_COUNTS[i].load(Ordering::Acquire);
    // SAFETY: by the contract, a function pointer of type `F`.
    unsafe { std::mem::transmute_copy(&at) }
}

/// In place of `tex_mip_job_add_entry_q(job, texinfo, target, prio)`:
/// four register arguments, nothing read above its return address; `rax`
/// (0 added, 1 the job's pages, 2 its ring) passed back.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_add_entry(job: u64, texinfo: u64, target: u64, prio: u64) -> u64 {
    use larp_hle::texevents::mips;
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(1) };
    let queued = mips::queued(texinfo as usize);
    let outcome = original(job, texinfo, target, prio);
    mips::asked(texinfo as usize, target as u8, queued, outcome as u32);
    outcome
}

/// In place of `tex_mip_request_eligible_q(class, slot, job, target,
/// force)`: the fifth argument is on the stack and is passed on there;
/// the result is al.
extern "system" fn mip_eligible(class: u32, slot: u16, job: *const u32, target: u8, force: u8) -> u8 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u32, u16, *const u32, u8, u8) -> u8 = unsafe { mip_original(0) };
    let local;
    let job = if force == 0 && let Some(scale) = larp_gpu::frame::mip_limits::scale() {
        // SAFETY: 0x20CF700 takes one job off the free list and zeros
        // these counters. Its owner fills it synchronously (0x1B2C36..
        // 0x1B2C7B) before submission at 0x1B2C83. The only eligibility
        // call (0x4F9A4C8) precedes the add-entry call (0x4F9A598) that
        // updates the counters. The verified leaf reads just these
        // three words and never stores the pointer (MipCounts::eligible).
        // Only this invocation's stack copy changes. The original code
        // still reads its own limits, and add-entry gets the real job.
        local = unsafe { eligibility_job(job, |n| scale.count(n)) };
        local.as_ptr()
    } else {
        job
    };
    let result = original(class, slot, job, target, force);
    #[cfg(feature = "diagnostics")]
    larp_hle::texevents::mips::eligible(class, slot, job as usize, target, force != 0, result != 0);
    result
}

/// # Safety
/// The three counters of the job being filled are initialized and readable
/// by the calling thread. No other job bytes need to be initialized.
unsafe fn eligibility_job(job: *const u32, count: impl Fn(u32) -> u32) -> [u32; 0x94 / 4] {
    const ENTRIES: usize = 0x70 / 4;
    const PAGES: usize = 0x74 / 4;
    const FRESH: usize = 0x90 / 4;
    let mut local = [0; 0x94 / 4];
    // SAFETY: only the fields named in the contract, never job padding.
    unsafe {
        local[FRESH] = count(job.add(FRESH).read_unaligned());
        local[ENTRIES] = count(job.add(ENTRIES).read_unaligned());
        local[PAGES] = job.add(PAGES).read_unaligned();
    }
    local
}

#[test]
fn eligibility_job_only_transforms_the_two_request_counts() {
    let mut job = [0xdead_beef; 0x94 / 4];
    job[0x70 / 4] = 1536;
    job[0x74 / 4] = 1025;
    job[0x90 / 4] = 381;
    let before = job;
    // SAFETY: the fixture owns all three counters for the duration of the call.
    let local = unsafe { eligibility_job(job.as_ptr(), |n| n / 3) };
    assert_eq!(job, before);
    let mut expected = [0; 0x94 / 4];
    expected[0x70 / 4] = 512;
    expected[0x74 / 4] = 1025;
    expected[0x90 / 4] = 127;
    assert_eq!(local, expected);
}

/// In place of `tex_stream_budget_lower_caps(&saved, shortfall, lo, hi)`.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_lower_caps(saved: u64, shortfall: u64, lo: u64, hi: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 = unsafe { mip_original(2) };
    let read = || {
        if saved == 0 {
            return 0;
        }
        // SAFETY: the title's i64 the function adds to, alive through its call.
        unsafe { (saved as *const i64).read_unaligned() }
    };
    let before = read();
    let result = original(saved, shortfall, lo, hi);
    larp_hle::texevents::mips::lowered(shortfall as i64, read().wrapping_sub(before));
    result
}

/// In place of `tex_stream_records_expire_q(map)`: the thread marked while
/// it runs.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_expire(map: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(3) };
    larp_hle::texevents::mips::expiring(true);
    let result = original(map);
    larp_hle::texevents::mips::expiring(false);
    result
}

/// In place of `tex_stream_handle_release(&handle)`: a live handle counted
/// before the call (which clears it).
#[cfg(feature = "diagnostics")]
extern "system" fn mip_release(handle: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64) -> u64 = unsafe { mip_original(4) };
    // SAFETY: the title's handle dword, alive through its own call.
    if handle != 0 && unsafe { (handle as *const u32).read_unaligned() } & 0x1FFF_FFFF != 0 {
        larp_hle::texevents::mips::released();
    }
    original(handle)
}

/// In place of `tex_stream_record_init_q`: seven arguments, the last three
/// on the stack (the sixth a float, passed on by its bits).
#[cfg(feature = "diagnostics")]
extern "system" fn mip_record_init(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64, u64, u64, u64, u64, u64) -> u64 = unsafe { mip_original(5) };
    larp_hle::texevents::mips::record_made();
    original(a, b, c, d, e, f, g)
}

/// In place of `tex_stream_owner_set_band(owner, band)`: the owner's band
/// (+13 bits 4-6) read before the call.
#[cfg(feature = "diagnostics")]
extern "system" fn mip_set_band(owner: u64, band: u64) -> u64 {
    // SAFETY: the function as it was (`mip_counts`).
    let original: extern "system" fn(u64, u64) -> u64 = unsafe { mip_original(6) };
    // SAFETY: the title's owner, alive through its own call.
    let old = if owner != 0 { (unsafe { (owner as *const u8).add(13).read() } >> 4) & 7 } else { 4 };
    larp_hle::texevents::mips::band_set(old, band as u8);
    original(owner, band)
}

/// Install one eligibility detour for adaptive limits and/or diagnostics.
/// Only diagnostics follow the other decisions. Call before the title runs.
pub fn mip_counts(blake3_hex: &str, base: usize) {
    let adaptive = std::env::var("LARP_ADAPTIVE_MIP_LIMITS").as_deref() == Ok("1");
    if !adaptive && !cfg!(feature = "diagnostics") {
        return;
    }
    let Some(m) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.mip_counts) else {
        tracing::warn!("hook: no mip eligibility hook for this build, keeping native limits");
        return;
    };
    #[cfg(feature = "diagnostics")]
    larp_hle::texevents::mips::hooked(larp_hle::texevents::mips::Globals {
        slots: base + m.slots,
        classes: base + m.classes,
        limits: base + m.limits,
        starved: base + m.starved,
        pressure: base + m.pressure,
        reserve: base + m.reserve,
        used: base + m.used,
        budget: base + m.budget,
        step: base + m.step,
        view: base + m.view,
        scales: base + m.scales,
        mip_bias: base + m.mip_bias,
        motion: base + m.motion,
    });
    let eligible = ("tex_mip_request_eligible_q", &m.eligible, mip_eligible as *const () as usize);
    #[cfg(not(feature = "diagnostics"))]
    let detours = [eligible];
    #[cfg(feature = "diagnostics")]
    let detours = [
        eligible,
        ("tex_mip_job_add_entry_q", &m.add_entry, mip_add_entry as *const () as usize),
        ("tex_stream_budget_lower_caps", &m.lower_caps, mip_lower_caps as *const () as usize),
        ("tex_stream_records_expire_q", &m.expire, mip_expire as *const () as usize),
        ("tex_stream_handle_release", &m.release, mip_release as *const () as usize),
        ("tex_stream_record_init_q", &m.record_init, mip_record_init as *const () as usize),
        ("tex_stream_owner_set_band", &m.set_band, mip_set_band as *const () as usize),
    ];
    for (i, (name, f, hook)) in detours.into_iter().enumerate() {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, &MIP_COUNTS[i]) } {
            Ok(()) if i == 0 && adaptive => {
                larp_gpu::frame::mip_limits::enable();
                tracing::info!("hook: adaptive mip limits enabled at title+{:#x}", f.rva);
            }
            Err(e) if i == 0 && adaptive => {
                tracing::warn!("hook: adaptive mip limits unavailable, keeping native limits: {e}");
            }
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (mip counts)", f.rva),
            Err(e) => tracing::debug!("hook: {name} at title+{:#x} not placed: {e} (mip counts)", f.rva),
        }
    }
}

/// `tex_bink_writeback_frame_planes` as it was, and where its player's
/// fields are (`larp_game::hooks::VideoPlanes`).
static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static VIDEO_FIELDS: [AtomicUsize; 9] = [const { AtomicUsize::new(0) }; 9];

/// In place of `tex_bink_writeback_frame_planes(player)`: the function
/// itself (it only writes cache lines back), then, as it decides, the
/// present planes of the set just decoded are told to the texture events
/// (`larp_gpu::texevents::video_written`) with their window-A pointers,
/// or why it did nothing. Wrapped: one argument in rcx, nothing read above
/// its return address; the other argument registers are passed on as they
/// come and `rax` is passed back.
extern "system" fn planes_written_back(player: u64, b: u64, c: u64, d: u64) -> u64 {
    use larp_hle::texevents::VideoSkip;
    // SAFETY: the function as it was.
    let original: extern "system" fn(u64, u64, u64, u64) -> u64 =
        unsafe { std::mem::transmute(WRITEBACK.load(Ordering::Acquire)) };
    let result = original(player, b, c, d);
    let field = |i: usize| VIDEO_FIELDS[i].load(Ordering::Relaxed);
    let [no_textures_at, state_at, playing, set_at, sets_at, set_stride, plane_stride, sets, planes] =
        std::array::from_fn(field);
    let p = player as *const u8;
    if p.is_null() {
        return result;
    }
    // SAFETY: the player the title passed, alive through its own call; the
    // offsets are the build's (`VideoPlanes`).
    let (no_textures, state) = unsafe { (p.add(no_textures_at).read(), p.add(state_at).read()) };
    if no_textures != 0 {
        larp_hle::texevents::video_skipped(VideoSkip::NoTextures);
        return result;
    }
    if usize::from(state) != playing {
        larp_hle::texevents::video_skipped(VideoSkip::NotPlaying);
        return result;
    }
    // SAFETY: as above.
    let set = unsafe { p.add(set_at).cast::<u32>().read_unaligned() };
    if set as usize >= sets {
        larp_hle::texevents::video_skipped(VideoSkip::SetIndex);
        return result;
    }
    let mut present = Vec::with_capacity(planes);
    for plane in 0..planes {
        // SAFETY: as above: the set's planes, 16 bytes each.
        let (buffer, allocate) = unsafe {
            let at = p.add(sets_at + set_stride * set as usize + plane_stride * plane);
            (at.cast::<u64>().read_unaligned(), at.add(8).cast::<u32>().read_unaligned())
        };
        if allocate != 0 && buffer != 0 {
            present.push((plane as u32, buffer as usize));
        }
    }
    larp_hle::texevents::video_written(pager_windows(), player as usize, set, &present);
    result
}

/// Detours the video player's write-back of a decoded frame's planes in
/// the image at `base`, if it is a build we have it for and the pager's
/// windows are known (`streamed_final` placed its detours: the plane
/// pointers are window-A addresses): each plane of the set just decoded
/// goes up whole into the host textures at its window-B address
/// (`larp_gpu::texevents`). Call after `streamed_final`, before the
/// title runs.
pub fn video_planes(blake3_hex: &str, base: usize) {
    let Some(v) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.video_planes) else {
        tracing::warn!("hook: none for this build (video planes): video planes get no statement of their write-back (texture events)");
        return;
    };
    if WINDOW_GLOBALS[0].load(Ordering::Relaxed) == 0 {
        tracing::warn!(
            "hook: tex_bink_writeback_frame_planes not placed: the pager's windows are not known; video \
             planes get no statement of their write-back (texture events)"
        );
        return;
    }
    let fields = [
        v.no_textures_at,
        v.state_at,
        usize::from(v.playing),
        v.set_at,
        v.sets_at,
        v.set_stride,
        v.plane_stride,
        v.sets as usize,
        v.planes as usize,
    ];
    for (slot, value) in VIDEO_FIELDS.iter().zip(fields) {
        slot.store(value, Ordering::Relaxed);
    }
    let f = &v.writeback;
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`, and no title code runs yet.
    match unsafe {
        larp_loader::detour(base + f.rva, f.entry, f.rip_relative, planes_written_back as *const () as usize, &WRITEBACK)
    } {
        Ok(()) => tracing::debug!("hook: tex_bink_writeback_frame_planes at title+{:#x} (texture events)", f.rva),
        Err(e) => tracing::warn!(
            "hook: tex_bink_writeback_frame_planes at title+{:#x} not placed: {e}; video planes get no \
             statement of their write-back (texture events)",
            f.rva
        ),
    }
}

/// TEMPORARY (phone audio): `aud_speech_line_play_q` and the two speech
/// prepares as they were.
#[cfg(feature = "diagnostics")]
static LINE_PLAY: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_SOUND: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static PREPARE_WITH_DSP: AtomicUsize = AtomicUsize::new(0);

/// A title string of at most 96 bytes, or `-` for a null pointer.
#[cfg(feature = "diagnostics")]
fn title_str(at: usize) -> String {
    if at == 0 {
        return "-".into();
    }
    // SAFETY: a string the title reads in the same function.
    let bytes = (0..96).map(|i| unsafe { ((at + i) as *const u8).read() }).take_while(|&b| b != 0);
    String::from_utf8_lossy(&bytes.collect::<Vec<_>>()).into_owned()
}

/// In place of `aud_speech_line_play_q(line, params)`: the function, and a
/// line naming the line, its volume type and route, the player index the
/// route set, the result and the speech sound and owner it made, which the
/// prepare lines name.
#[cfg(feature = "diagnostics")]
extern "system" fn speech_line_play(line: usize, params: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(LINE_PLAY.load(Ordering::Acquire)) };
    // SAFETY: the title's line and its sound parameters, which the function reads.
    let ((context, other, kind), route, player) = unsafe {
        let desc = ((line + 48) as *const usize).read();
        let names = if desc == 0 {
            ("-".to_string(), "-".to_string(), u32::MAX)
        } else {
            (
                title_str((desc as *const usize).read()),
                title_str(((desc + 8) as *const usize).read()),
                ((desc + 16) as *const u32).read(),
            )
        };
        (names, ((params + 96) as *const u32).read(), ((params + 404) as *const u8).read())
    };
    let result = original(line, params);
    // SAFETY: as above; the sound the function stored, live unless its state is 6.
    let (sound, owner) = unsafe {
        let sound = ((line + 24) as *const usize).read();
        let live = sound != 0 && ((sound + 532) as *const u32).read() != 6;
        (sound, if live { ((sound + 456) as *const usize).read() } else { 0 })
    };
    tracing::debug!(
        %context,
        %other,
        volume_type = kind,
        route = format_args!("{route:#010x}"),
        player,
        played = result as u8,
        sound = format_args!("{sound:#x}"),
        owner = format_args!("{owner:#x}"),
        "speech line"
    );
    result
}

/// The last result each speech owner's prepare gave, by function.
#[cfg(feature = "diagnostics")]
fn speech_prepared(which: &'static str, owner: usize, slot: usize, result: u32) {
    static LAST: std::sync::Mutex<Option<std::collections::HashMap<(&'static str, usize), u32>>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let before = last.get_or_insert_with(Default::default).insert((which, owner), result);
    if before != Some(result) {
        tracing::debug!(
            owner = format_args!("{owner:#x}"),
            slot = format_args!("{slot:#x}"),
            before = ?before,
            result,
            "speech {which}: result changed (0 ready, 1 pending, 2 failed)"
        );
    }
}

#[cfg(feature = "diagnostics")]
extern "system" fn speech_prepare_sound(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_SOUND.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare", owner, slot, result as u32);
    result
}

#[cfg(feature = "diagnostics")]
extern "system" fn speech_prepare_with_dsp(owner: usize, slot: usize, a3: usize) -> u64 {
    // SAFETY: the function as it was.
    let original: extern "system" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(PREPARE_WITH_DSP.load(Ordering::Acquire)) };
    let result = original(owner, slot, a3);
    speech_prepared("prepare with DSP presets", owner, slot, result as u32);
    result
}

/// TEMPORARY (phone audio): detours the title's speech line play and its
/// speech prepares, in a diagnostics build, to log what each line does.
/// Call before the title runs.
#[cfg(feature = "diagnostics")]
pub fn speech(blake3_hex: &str, base: usize) {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.speech) else {
        tracing::warn!("hook: none for this build (speech): no speech lines are logged");
        return;
    };
    let hooks: [(&str, larp_game::hooks::Function, usize, &AtomicUsize); 3] = [
        ("aud_speech_line_play_q", s.line_play, speech_line_play as *const () as usize, &LINE_PLAY),
        ("aud_speech_prepare_sound_q", s.prepare_sound, speech_prepare_sound as *const () as usize, &PREPARE_SOUND),
        ("aud_speech_prepare_with_dsp_q", s.prepare_with_dsp, speech_prepare_with_dsp as *const () as usize, &PREPARE_WITH_DSP),
    ];
    for (name, f, hook, original) in hooks {
        // SAFETY: the table is for this exact image (its hash), mapped at
        // `base`, and no title code runs yet.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, original) } {
            Ok(()) => tracing::debug!("hook: {name} at title+{:#x} (speech lines)", f.rva),
            Err(e) => tracing::warn!("hook: {name} at title+{:#x} not placed: {e} (speech lines)", f.rva),
        }
    }
}

static ORIG_PED_DESIRED_SCALE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PED_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_PED_SCENARIO_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_VEHICLE_DENSITY: AtomicUsize = AtomicUsize::new(0);
static ORIG_VEHICLE_PARKED_DENSITY: AtomicUsize = AtomicUsize::new(0);

static HOOK_CROWD_CAP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
static HOOK_CROWD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());
static HOOK_TRAFFIC: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1.0_f32.to_bits());

macro_rules! pop_density_hook {
    ($name:ident, $orig:ident, $scale:ident) => {
        #[unsafe(naked)]
        extern "C" fn $name() {
            core::arch::naked_asm!(
                "pushfq",
                "sub rsp, 0x20",
                "call qword ptr [rip + {orig}]",
                "vmulss xmm0, xmm0, dword ptr [rip + {scale}]",
                "add rsp, 0x20",
                "popfq",
                "ret",
                orig = sym $orig,
                scale = sym $scale,
            )
        }
    };
}

pop_density_hook!(ped_desired_scale_hook, ORIG_PED_DESIRED_SCALE, HOOK_CROWD_CAP);
pop_density_hook!(ped_density_hook, ORIG_PED_DENSITY, HOOK_CROWD);
pop_density_hook!(ped_scenario_density_hook, ORIG_PED_SCENARIO_DENSITY, HOOK_CROWD);
pop_density_hook!(vehicle_density_hook, ORIG_VEHICLE_DENSITY, HOOK_TRAFFIC);
pop_density_hook!(vehicle_parked_density_hook, ORIG_VEHICLE_PARKED_DENSITY, HOOK_TRAFFIC);

fn install_population_group(
    specs: &[(&str, &larp_game::hooks::Function, usize, &AtomicUsize)],
    mut place: impl FnMut(&str, &larp_game::hooks::Function, usize, &AtomicUsize) -> bool,
) -> usize {
    specs
        .iter()
        .take_while(|&&(name, f, hook, slot)| place(name, f, hook, slot))
        .count()
}

/// The original of the load workers' pool phase and of the early constants upload.
static POOL_PHASE: AtomicUsize = AtomicUsize::new(0);
static EARLY_UPLOAD: AtomicUsize = AtomicUsize::new(0);
/// One load worker at a time in the pool phase.
static POOL_PHASE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
thread_local! {
    /// This thread is inside the pool phase already (it called itself): no second lock.
    static IN_POOL_PHASE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

extern "system" fn pool_phase(index: u32) {
    // SAFETY: the phase as it was, with its one argument.
    let original: extern "system" fn(u32) = unsafe { std::mem::transmute(POOL_PHASE.load(Ordering::Acquire)) };
    if IN_POOL_PHASE.with(std::cell::Cell::get) {
        return original(index);
    }
    let _one = POOL_PHASE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    IN_POOL_PHASE.with(|c| c.set(true));
    original(index);
    IN_POOL_PHASE.with(|c| c.set(false));
}

/// Bounds no test passes (each minimum above its maximum), 16-byte aligned as the scan reads
/// them: an object with no pointer is passed over as one out of view.
#[repr(C, align(16))]
struct Bounds([f32; 8]);
static NO_BOUNDS: Bounds = Bounds([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0]);
static NULL_BOUNDS_SAID: std::sync::Once = std::sync::Once::new();

/// In place of the scan's call of the bounds getter (`object + 0x70`).
extern "system" fn bounds_of(object: usize) -> usize {
    if object == 0 {
        NULL_BOUNDS_SAID.call_once(|| {
            tracing::info!("entity scan: an object slot with no pointer passed over (the title would read address 0x70)");
        });
        return std::ptr::addr_of!(NO_BOUNDS) as usize;
    }
    object + 0x70
}

/// Where ring pool 1's base and state are (the image's base added), and whether both were seen
/// set (it stays made).
static RING_BASE_AT: AtomicUsize = AtomicUsize::new(0);
static RING_STATE_AT: AtomicUsize = AtomicUsize::new(0);
static RING_READY: AtomicBool = AtomicBool::new(false);
static EARLY_SKIP_SAID: std::sync::Once = std::sync::Once::new();

extern "system" fn early_upload(context: usize, table: usize, buffer: usize) -> usize {
    // SAFETY: the upload as it was, with its three arguments.
    let original: extern "system" fn(usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(EARLY_UPLOAD.load(Ordering::Acquire)) };
    if table != 0 && buffer == 0 && !RING_READY.load(Ordering::Acquire) {
        // SAFETY: two words of the title's image, read only.
        let made = unsafe {
            std::ptr::read_volatile(RING_BASE_AT.load(Ordering::Relaxed) as *const u64) != 0
                && std::ptr::read_volatile(RING_STATE_AT.load(Ordering::Relaxed) as *const u64) != 0
        };
        if !made {
            EARLY_SKIP_SAID.call_once(|| {
                tracing::info!("constants: an upload before ring pool 1 is made left for the next frame (the title would stop on the empty pool)");
            });
            return 0;
        }
        RING_READY.store(true, Ordering::Release);
    }
    original(context, table, buffer)
}

/// Places the three guards of `larp_game::hooks::TitleGuards` in the image at `base`, if it is
/// a build we have them for: the load workers' pool phase one at a time, the entity scan passing
/// over a slot with no object, and the early constants upload waiting for its ring pool. Each
/// is checked against the image's bytes first and placed or not on its own.
/// `LARP_TITLE_GUARDS=0` places none. Call before the title runs.
pub fn title_guards(blake3_hex: &str, base: usize) {
    if std::env::var("LARP_TITLE_GUARDS").is_ok_and(|v| matches!(v.trim(), "0" | "off")) {
        tracing::info!("title guards: off (LARP_TITLE_GUARDS=0)");
        return;
    }
    let Some(g) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.title_guards.as_ref()) else {
        tracing::warn!("hook: none for this build (title guards): the load race, the null entity and the early upload stay as the title has them");
        return;
    };
    let mut placed = Vec::new();
    let f = &g.pool_phase;
    // SAFETY: the table is for this exact image (its hash), mapped at `base`, and no title code
    // runs yet; `detour` compares the entry bytes first.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, pool_phase as *const () as usize, &POOL_PHASE) } {
        Ok(()) => placed.push("load pool phase one worker at a time"),
        Err(e) => tracing::warn!("hook: the load pool phase at title+{:#x} not placed: {e}", f.rva),
    }
    // SAFETY: five bytes of this exact image's code, read only.
    let getter = unsafe { std::slice::from_raw_parts((base + g.bounds_getter) as *const u8, 5) };
    if getter == g.bounds_getter_bytes {
        // SAFETY: a direct call of this exact image (compared by `call_site`), to a getter whose
        // bytes were compared above; the hook has its signature; no title code runs yet.
        match unsafe { larp_loader::call_site(base + g.bounds_call.rva, &g.bounds_call.bytes, bounds_of as *const () as usize) } {
            Ok(()) => placed.push("entity scan's null object"),
            Err(e) => tracing::warn!("hook: the entity scan's bounds call at title+{:#x} not changed: {e}", g.bounds_call.rva),
        }
    } else {
        tracing::warn!("hook: the entity bounds getter at title+{:#x} is not the code the table names", g.bounds_getter);
    }
    RING_BASE_AT.store(base + g.ring_base, Ordering::Relaxed);
    RING_STATE_AT.store(base + g.ring_state, Ordering::Relaxed);
    let f = &g.early_upload;
    // SAFETY: as for the pool phase.
    match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, early_upload as *const () as usize, &EARLY_UPLOAD) } {
        Ok(()) => placed.push("early constants upload"),
        Err(e) => tracing::warn!("hook: the early constants upload at title+{:#x} not placed: {e}", f.rva),
    }
    tracing::info!("title guards: {}", if placed.is_empty() { "none placed".to_owned() } else { placed.join(", ") });
}

/// Detours the title's population density getters in the image at `base` so
/// the crowd and traffic density sliders adjust ambient spawns live (larpcity #2563).
pub fn population(blake3_hex: &str, base: usize) {
    let Some(p) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.population.as_ref()) else {
        tracing::warn!("hook: none for this build (population): crowd/traffic sliders do nothing");
        larp_hle::population::mark_hooked(false, false);
        return;
    };
    let mut place = |name: &str, f: &larp_game::hooks::Function, hook: usize, slot: &AtomicUsize| -> bool {
        // SAFETY: exact verified prologues in mapped image `base` before title execution starts.
        match unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, hook, slot) } {
            Ok(()) => {
                tracing::debug!("hook: {name} at title+{:#x}", f.rva);
                true
            }
            Err(e) => {
                tracing::warn!("hook: {name} at title+{:#x} not placed: {e}", f.rva);
                false
            }
        }
    };
    let crowd_specs = [
        ("ped desired scale", &p.ped_desired_scale, ped_desired_scale_hook as *const () as usize, &ORIG_PED_DESIRED_SCALE),
        ("ped density", &p.ped_density, ped_density_hook as *const () as usize, &ORIG_PED_DENSITY),
        ("ped scenario density", &p.ped_scenario_density, ped_scenario_density_hook as *const () as usize, &ORIG_PED_SCENARIO_DENSITY),
    ];
    let traffic_specs = [
        ("vehicle density", &p.vehicle_density, vehicle_density_hook as *const () as usize, &ORIG_VEHICLE_DENSITY),
        ("vehicle parked density", &p.vehicle_parked_density, vehicle_parked_density_hook as *const () as usize, &ORIG_VEHICLE_PARKED_DENSITY),
    ];
    let crowd_placed = install_population_group(&crowd_specs, &mut place);
    let traffic_placed = install_population_group(&traffic_specs, &mut place);
    let (crowd_ok, traffic_ok) = (crowd_placed == crowd_specs.len(), traffic_placed == traffic_specs.len());
    if !crowd_ok {
        tracing::warn!(
            "hook: crowd population hooks incomplete ({crowd_placed} of {} placed); crowd_density stays at 1.0",
            crowd_specs.len()
        );
    }
    if !traffic_ok {
        tracing::warn!(
            "hook: traffic population hooks incomplete ({traffic_placed} of {} placed); traffic_density stays at 1.0",
            traffic_specs.len()
        );
    }
    larp_hle::population::mark_hooked(crowd_ok, traffic_ok);
    larp_hle::population::set_hook_targets(&HOOK_CROWD_CAP, &HOOK_CROWD, &HOOK_TRAFFIC);
}

#[cfg(test)]
mod range_allocator_tests {
    use super::*;

    #[test]
    fn slot_lock_spans_the_original_call_and_preserves_its_arguments_and_result() {
        #[derive(Debug, PartialEq)]
        enum Event {
            Lock(usize),
            Ensure(usize, u32, usize),
            Unlock(usize),
        }
        static EVENTS: std::sync::Mutex<Vec<Event>> = std::sync::Mutex::new(Vec::new());
        extern "system" fn lock(object: usize) {
            EVENTS.lock().unwrap().push(Event::Lock(object));
        }
        extern "system" fn original(this: usize, size: u32, slot: usize) -> usize {
            EVENTS.lock().unwrap().push(Event::Ensure(this, size, slot));
            usize::MAX - 1
        }
        extern "system" fn unlock(object: usize) {
            EVENTS.lock().unwrap().push(Event::Unlock(object));
        }

        let capacity = 5603_u32;
        let (watermark, head_a, head_b) = (2800_u16, 5601_u16, 5602_u16);
        let hook = RangeAllocatorHook {
            object: 0x42,
            lock,
            unlock,
            capacity: std::ptr::addr_of!(capacity) as usize,
            watermark: std::ptr::addr_of!(watermark) as usize,
            head_a: std::ptr::addr_of!(head_a) as usize,
            head_b: std::ptr::addr_of!(head_b) as usize,
            logged: AtomicBool::new(false),
        };
        for size in [u32::MAX, 0] {
            // SAFETY: the mock functions accept these arguments, and the four
            // globals above remain live and aligned throughout both calls.
            let result = unsafe { hook.ensure(original, 11, size, 22) };
            assert_eq!(result, usize::MAX - 1);
            assert!(hook.logged.load(Ordering::Relaxed));
            let events = std::mem::take(&mut *EVENTS.lock().unwrap());
            assert_eq!(events, [Event::Lock(0x42), Event::Ensure(11, size, 22), Event::Unlock(0x42)]);
        }
    }
}

#[cfg(test)]
mod backbuffer_budget_tests {
    use super::{backbuffer_budget_for, backbuffer_target, budget_now};
    use crate::mods::UltrawideTarget;

    #[test]
    fn only_listed_sizes_are_budgeted_before_the_title_runs() {
        // Listed: the environment's size is the run's.
        assert_eq!(budget_now(Some((1920, 1080)), false), Some((1920, 1080)));
        assert_eq!(budget_now(Some((3840, 2160)), false), Some((3840, 2160)));
        // 16:10: waits for the first settings apply, which takes 2560x1440
        // when the any-resolution patches did not go in.
        assert_eq!(budget_now(Some((2560, 1600)), false), None);
        assert_eq!(budget_now(Some((3840, 2400)), false), None);
        assert_eq!(budget_now(None, false), None);
        assert_eq!(budget_now(Some((1920, 1080)), true), None);
        assert_eq!(budget_now(Some((3840, 2160)), true), None);
    }

    #[test]
    fn budgets_match_the_title_at_every_listed_output() {
        // Series X stock (two 4K buffers) and Series S stock (1080p + the UI plane's 4K set).
        assert_eq!(backbuffer_budget_for(3840, 2160, None), Some(0x0400_0000));
        assert_eq!(backbuffer_budget_for(1920, 1080, None), Some(0x0520_0000));
        assert_eq!(backbuffer_budget_for(2560, 1440, None), Some(0x05E0_0000));
        assert_eq!(backbuffer_budget_for(1664, 936, None), Some(0x04E0_0000));
        assert_eq!(backbuffer_budget_for(1280, 720, None), Some(0x0480_0000));
        assert_eq!(backbuffer_budget_for(0, 0, None), None);
    }

    #[test]
    fn budgets_at_16_10_hold_the_larger_ui_plane() {
        // The output's two buffers and the UI plane's two at 3840x2400, or
        // 3878x2424 (31x19 tiles) with the native-scale pause map adjustment.
        assert_eq!(backbuffer_budget_for(2560, 1600, None), Some(0x0680_0000));
        assert_eq!(backbuffer_budget_for(1920, 1200, None), Some(0x05A0_0000));
        assert_eq!(backbuffer_budget_for(3840, 2400, None), Some(0x0920_0000));
    }

    #[test]
    fn only_applied_patches_override_the_title_and_its_dlaa_size() {
        let title = (2560, 1440);
        let pending = Some(UltrawideTarget { output: (3440, 1440), ui: (6450, 2700), hosted: true });
        assert_eq!(backbuffer_target(title, pending, || true), ((3440, 1440), Some((6450, 2700))));
        assert_eq!(backbuffer_target(title, pending, || false), (title, None));
        assert_eq!(backbuffer_target(title, None, || panic!("no patcher")), (title, None));
    }

    #[test]
    fn budgets_include_the_actual_ultrawide_ui_and_tile_padding() {
        for (w, h, expected) in [
            (5120, 2160, 0x0B20_0000), // 5171x2182 UI after the pause map adjustment
            (5160, 2160, 0x0B40_0000),
            (3440, 1440, 0x0800_0000),
            (5120, 1440, 0x0BC0_0000),
            (2560, 1080, 0x06C0_0000),
            (2560, 1600, 0x0680_0000),
        ] {
            let ui = larp_ultrawide::ui_size((w, h));
            assert_eq!(ui, larp_game::settings::ui_plane(w, h));
            assert_eq!(backbuffer_budget_for(w, h, Some(ui)), Some(expected), "{w}x{h}");
        }
        assert_eq!(backbuffer_budget_for(3440, 1440, Some((6450, 2700))), Some(0x0B60_0000));
        assert_eq!(backbuffer_budget_for(3840, 2160, Some((3840, 2160))), Some(0x0800_0000));
    }

    #[test]
    fn the_ui_plane_is_the_size_larp_ultrawide_lays_the_ui_out_at() {
        let def = larp_game::settings::SETTINGS
            .iter()
            .find(|s| s.key == "resolution")
            .unwrap();
        for c in def.choices {
            let (w, h) = larp_game::settings::size_of(c.value);
            if !larp_game::settings::title_lists(w, h) {
                assert_eq!(
                    larp_game::settings::ui_plane(w, h),
                    larp_ultrawide::ui_size((w, h)),
                    "{}",
                    c.text
                );
            }
        }
    }
}

#[cfg(test)]
mod mip_budget_cap_tests {
    use super::{parse_mip_cap_mode, parse_world_max_cap, write_cap};

    #[test]
    fn mip_cap_env_parsing_and_cap_bitfield_preservation() {
        assert_eq!(parse_mip_cap_mode(None), 0);
        assert_eq!(parse_mip_cap_mode(Some("")), 0);
        assert_eq!(parse_mip_cap_mode(Some("off")), 0);
        assert_eq!(parse_mip_cap_mode(Some("peds")), 1);
        assert_eq!(parse_mip_cap_mode(Some("all")), 2);
        assert_eq!(parse_mip_cap_mode(Some("band3")), 3);

        assert_eq!(parse_world_max_cap(None), 3);
        assert_eq!(parse_world_max_cap(Some("0")), 1);
        assert_eq!(parse_world_max_cap(Some("2")), 2);
        assert_eq!(parse_world_max_cap(Some("99")), 3);
        assert_eq!(parse_world_max_cap(Some("bad")), 3);

        // `write_cap` updates bits 1..=3 while preserving bit 0 and bits 4..=7.
        let mut byte: u8 = 0b1010_0001;
        let next = unsafe { write_cap(&mut byte, byte, 3) };
        assert_eq!(next, 0b1010_0111);
        assert_eq!(byte, 0b1010_0111);
        let next2 = unsafe { write_cap(&mut byte, byte, 1) };
        assert_eq!(next2, 0b1010_0011);
        assert_eq!(byte, 0b1010_0011);
    }
}
