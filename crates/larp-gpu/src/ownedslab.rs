//! Host copies of memory the GPU owns outside the title's alias pool
//! (`crate::shadow`'s owned copies), placed in heaps shared by many.
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! A copy goes to the fullest heap with room for it, so that the others
//! empty, and a heap with no copy left goes, but for one. A range is free
//! again once the host has destroyed the buffer placed there ([`Tag`]): no
//! list, descriptor slot or submission names it then. Bytes never placed
//! before are zeroed, as a committed buffer's are, since the heap is made
//! zeroed. A range used again holds a former copy's: its user clears it
//! ([`Made::stale`], [`Made::clear`]). A copy larger than [`LARGEST`] is
//! committed as before, and so is one whose heap or placement the host
//! refuses.
//!
//! Before this a range was never placed twice, and one copy kept its whole
//! heap: after minutes of play 704 MB of heaps held 392 MB of copies on a
//! 6 GB card, and 880 MiB held 410 MiB on an 8 GB one. Adapted from VODKA
//! #1441 (adwen-007, with Antoniazog493's range-lifetime and owned-copy
//! clearing design). Free lists with the range tied to the buffer's life are
//! from larpcity/larp#3462. `LARP_COPY_SLAB_REUSE=0` brings back ranges
//! never placed twice (fullest first and the release of empty heaps stay).
//!
//! A heap is made only while the heaps kept, with it, stay within twice the
//! copies alive and [`SLACK`] ([`may_grow`]). Two threads that find no room
//! at once both make a heap (the check and the making are not one step: the
//! lock is let go for the driver's call), so the bound can pass by a heap
//! for each; the extra empties as copies are let go.
//!
//! **What runs where.** The lock of a [`Slabs`] is held for bookkeeping
//! alone: a heap is made (`make_heap`: the driver, accounting, naming) and
//! dropped (its release waits in the driver) with it let go, and so is the
//! `make` of a buffer (adapted from VODKA #1644, larpcity/larp #6276,
//! VictoryX-dev/Revive #110). [`Tag::release`] runs inside the host's
//! destruction of a buffer, on any thread: it only gives the range back, and
//! a heap that goes with it waits in `Slabs::gone` for the next [`buffer`]
//! of the same kind to drop it.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use windows::Win32::Foundation::{E_NOINTERFACE, E_POINTER, S_OK};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps kept for them
/// (those waiting in `Slabs::gone` included).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The bytes a copy of `size` bytes takes in a heap; `None` for one to commit
/// on its own.
fn bytes_of(size: u64) -> Option<u64> {
    (size != 0 && size <= LARGEST).then(|| size.next_multiple_of(ALIGN))
}

/// A heap copies are placed in.
struct Slab<H> {
    heap: H,
    /// From here on nothing was placed yet: the bytes are zeroed.
    fresh: u64,
    /// The ranges free again below `fresh`, by offset: their bytes. No two
    /// touch.
    free: BTreeMap<u64, u64>,
    live: u64,
}

impl<H> Slab<H> {
    /// Where `bytes` go in this heap, taken, and whether a copy was there
    /// before. Without `reuse` only bytes never placed are taken.
    fn take(&mut self, bytes: u64, reuse: bool) -> Option<(u64, bool)> {
        let free = if reuse {
            self.free
                .iter()
                .find(|&(_, &len)| len >= bytes)
                .map(|(&at, &len)| (at, len))
        } else {
            None
        };
        let (at, stale) = match free {
            Some((at, len)) => {
                self.free.remove(&at);
                if len > bytes {
                    self.free.insert(at + bytes, len - bytes);
                }
                (at, true)
            }
            None if self.fresh + bytes <= HEAP => {
                self.fresh += bytes;
                (self.fresh - bytes, false)
            }
            None => return None,
        };
        self.live += bytes;
        Some((at, stale))
    }

    /// Gives `[at, at + bytes)` back, joined with the free ranges it touches.
    fn give_back(&mut self, mut at: u64, mut bytes: u64) {
        self.live -= bytes;
        if let Some(after) = self.free.remove(&(at + bytes)) {
            bytes += after;
        }
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, bytes) = (before, len + bytes);
        }
        self.free.insert(at, bytes);
    }

    /// Whether this heap, with no copy in it, is worth keeping for the next
    /// copies: any is, if ranges are used again; else one with room for
    /// the largest copy in the bytes never placed.
    fn spare(&self, reuse: bool) -> bool {
        reuse || HEAP - self.fresh >= LARGEST
    }
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests), by a number no other heap has had.
struct Slabs<H> {
    counts: Counts,
    heaps: BTreeMap<u64, Slab<H>>,
    made: u64,
    /// Heaps to let go, with no copy in them: dropped by whoever [`drain`]s
    /// them, with the lock let go (their release waits in the driver).
    ///
    /// [`drain`]: Slabs::drain
    gone: Vec<H>,
}

/// A range of a heap of [`Slabs`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Range {
    heap: u64,
    at: u64,
    bytes: u64,
}

impl<H: Clone> Slabs<H> {
    const fn new() -> Self {
        Slabs {
            counts: Counts {
                live: AtomicU64::new(0),
                kept: AtomicU64::new(0),
            },
            heaps: BTreeMap::new(),
            made: 0,
            gone: Vec::new(),
        }
    }

    /// A range of `bytes` (on 64 KiB), its heap, and whether a copy was there
    /// before, in the fullest heap with room: the emptiest are then left to
    /// empty. `None` if no heap has room.
    fn take(&mut self, bytes: u64, reuse: bool) -> Option<(H, Range, bool)> {
        // (Not those with fewer free bytes than `bytes`: none fits.)
        let mut fullest: Vec<(u64, u64)> = self
            .heaps
            .iter()
            .filter(|(_, slab)| HEAP - slab.live >= bytes)
            .map(|(&n, slab)| (slab.live, n))
            .collect();
        fullest.sort_unstable_by(|a, b| b.cmp(a));
        let found = fullest.into_iter().find_map(|(_, n)| {
            let slab = self.heaps.get_mut(&n)?;
            let (at, stale) = slab.take(bytes, reuse)?;
            Some((slab.heap.clone(), Range { heap: n, at, bytes }, stale))
        })?;
        self.counts.live.fetch_add(bytes, Relaxed);
        Some(found)
    }

    /// Whether a heap may be made for a copy of `bytes`.
    fn may_grow(&self, bytes: u64) -> bool {
        may_grow(
            self.counts.live.load(Relaxed),
            self.counts.kept.load(Relaxed),
            bytes,
        )
    }

    /// The heap `heap`, made, takes in the first `bytes` of it: its range.
    fn add(&mut self, heap: H, bytes: u64) -> (H, Range, bool) {
        self.made += 1;
        self.heaps.insert(
            self.made,
            Slab {
                heap: heap.clone(),
                fresh: bytes,
                free: BTreeMap::new(),
                live: bytes,
            },
        );
        self.counts.kept.fetch_add(HEAP, Relaxed);
        self.counts.live.fetch_add(bytes, Relaxed);
        (
            heap,
            Range {
                heap: self.made,
                at: 0,
                bytes,
            },
            false,
        )
    }

    /// The buffer in `range` is gone. A heap that goes with it is not
    /// dropped here (its release waits in the driver, and this runs in the
    /// host's destruction of the buffer): it waits in `gone`, still kept.
    fn give_back(&mut self, range: Range, reuse: bool) {
        let Some(slab) = self.heaps.get_mut(&range.heap) else {
            return;
        };
        slab.give_back(range.at, range.bytes);
        self.counts.live.fetch_sub(range.bytes, Relaxed);
        let (empty, spare) = (slab.live == 0, slab.spare(reuse));
        if !empty {
            return;
        }
        // One empty heap stays, for the next copies.
        let another = self
            .heaps
            .iter()
            .any(|(&n, other)| n != range.heap && other.live == 0 && other.spare(reuse));
        if spare && !another {
            return;
        }
        if let Some(slab) = self.heaps.remove(&range.heap) {
            self.gone.push(slab.heap);
        }
    }

    /// The heaps to let go: the caller drops them with the lock let go.
    #[must_use]
    fn drain(&mut self) -> Vec<H> {
        let gone = std::mem::take(&mut self.gone);
        self.counts
            .kept
            .fetch_sub(HEAP * gone.len() as u64, Relaxed);
        gone
    }
}

fn lock<H>(slabs: &Mutex<Slabs<H>>) -> MutexGuard<'_, Slabs<H>> {
    slabs.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range for a buffer of `size` bytes, its heap, and whether a copy was
/// there before; `make` makes a heap if none has room, with no lock held.
/// `None` for a copy to commit on its own, or with the slabs not `enabled`.
fn place_owned<H: Clone>(
    slabs: &Mutex<Slabs<H>>,
    size: u64,
    enabled: bool,
    reuse: bool,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, Range, bool)> {
    if !enabled {
        return None;
    }
    let bytes = bytes_of(size)?;
    let (gone, took) = {
        let mut slabs = lock(slabs);
        let gone = slabs.drain();
        let took = match slabs.take(bytes, reuse) {
            Some(placed) => Ok(placed),
            None => Err(slabs.may_grow(bytes)),
        };
        (gone, took)
    };
    drop(gone);
    match took {
        Ok(placed) => Some(placed),
        Err(false) => None,
        Err(true) => {
            let heap = make()?;
            Some(lock(slabs).add(heap, bytes))
        }
    }
}

/// The buffer in `range` is gone, in the host's destruction of it: the
/// bookkeeping alone, whatever thread this is.
fn release<H: Clone>(slabs: &Mutex<Slabs<H>>, range: Range, reuse: bool) {
    lock(slabs).give_back(range, reuse);
}

/// A range given back off the host's callback (a buffer not made): the heap
/// that goes with it, and any left by [`release`], is dropped here, with the
/// lock let go.
fn give_back<H: Clone>(slabs: &Mutex<Slabs<H>>, range: Range, reuse: bool) {
    let gone = {
        let mut slabs = lock(slabs);
        slabs.give_back(range, reuse);
        slabs.drain()
    };
    drop(gone);
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa.
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new());
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new());

fn slabs(shared: bool) -> &'static Mutex<Slabs<ID3D12Heap>> {
    if shared { &SHARED } else { &SLABS }
}

/// Owned-copy slab placement defaults on (VGLALALA, vodka#1634).
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_COPY_SLAB", "owned-copy slab heaps")
}

/// Ranges given back are placed again by default (`LARP_COPY_SLAB_REUSE=0`:
/// never, as before the free lists).
fn reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_COPY_SLAB_REUSE",
        "reuse of freed owned-copy slab ranges",
    )
}

/// Held by the tests that place in the card's real slabs (with a D3D12
/// host): they share [`SLABS`], so they run one at a time.
#[cfg(test)]
pub(crate) static HOST_SLAB_TESTS: Mutex<()> = Mutex::new(());

/// The bytes of copies placed in the card's heaps, and of those heaps.
#[cfg(test)]
pub(crate) fn bytes() -> [u64; 2] {
    let slabs = lock(slabs(false));
    [
        slabs.counts.live.load(Relaxed),
        slabs.counts.kept.load(Relaxed),
    ]
}

/// [`LARGEST`] zeroed bytes in the card's memory, which nothing writes: what
/// a range used again is cleared from. `None` if the host cannot make it.
pub(crate) fn zeros() -> Option<&'static ID3D12Resource> {
    static ZEROS: OnceLock<ID3D12Resource> = OnceLock::new();
    if ZEROS.get().is_none() {
        let buffer = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, LARGEST)?;
        crate::host::name(&buffer, || "zeros for copies placed again".to_owned());
        let _ = ZEROS.set(buffer);
    }
    ZEROS.get()
}

/// What [`buffer`] made.
pub(crate) struct Made {
    pub(crate) buffer: ID3D12Resource,
    /// A former copy's bytes are in it, not zeros: to clear before its use.
    pub(crate) stale: bool,
    /// What clears a stale range of the card's memory: a copy of its length
    /// from the start of this (zeros). Some exactly when the range is stale
    /// and in the card's memory. A stale range of the PC's memory (`shared`)
    /// is cleared through its mapping by the caller.
    pub(crate) clear: Option<&'static ID3D12Resource>,
}

/// A buffer of `size` bytes that `make` places in the heap and at the offset
/// it is given, in the PC's memory (`shared`) or the card's. `None` for a
/// copy to commit on its own: one too large, with the slabs off for the
/// card's memory (`LARP_COPY_SLAB=0`), or with no zeros to clear a range used
/// again from.
pub(crate) fn buffer(
    size: u64,
    shared: bool,
    make: impl FnOnce(&ID3D12Heap, u64) -> Option<ID3D12Resource>,
) -> Option<Made> {
    bytes_of(size)?;
    let on = shared || enabled();
    // What clears a range used again must be there before one is.
    let zeros = if on && !shared { Some(zeros()?) } else { None };
    let (slabs, reuse) = (slabs(shared), reuse());
    let (heap, range, stale) = place_owned(slabs, size, on, reuse, || make_heap(shared))?;
    // The buffer holds its heap as well (larpcity/larp#5400): the slabs let
    // go of an empty heap once the last range in it is given back, which is
    // inside the host's destruction of that buffer, and the heap must not go
    // before the buffer has.
    let Some(buffer) = make(&heap, range.at).filter(|buffer| crate::poolheap::hold(buffer, &heap))
    else {
        give_back(slabs, range, reuse);
        return None;
    };
    if let Err(error) = Tag::tie(&buffer, shared, range) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%error, "host copies: a buffer could not be tied to its range: made on its own (said once)"));
        drop(buffer);
        give_back(slabs, range, reuse);
        return None;
    }
    Some(Made {
        buffer,
        stale,
        clear: zeros.filter(|_| stale),
    })
}

/// Adapted from larpcity/larp#5400.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<Made> {
    static ON: OnceLock<bool> = OnceLock::new();
    if size == 0
        || size > LARGEST
        || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers")
    {
        return None;
    }
    let host = crate::host::host()?;
    let made = buffer(size, shared, |heap, at| {
        host.uav_buffer_from(heap, at, size)
    })?;
    crate::host::note_buffer(
        if shared { "shared" } else { "unordered access" },
        &made.buffer,
        size,
    );
    Some(made)
}

/// The range of a placed buffer, held by the buffer itself as its private
/// data: the host lets go of it when it destroys the buffer, and the range is
/// free from then on. A COM object with nothing but its count.
#[repr(C)]
struct Tag {
    methods: &'static Methods,
    references: AtomicU32,
    shared: bool,
    range: Range,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

impl Tag {
    const METHODS: &'static Methods = &Methods {
        query: Tag::query,
        add_ref: Tag::add_ref,
        release: Tag::release,
    };

    fn tie(buffer: &ID3D12Resource, shared: bool, range: Range) -> windows::core::Result<()> {
        // {5B0D8C1E-2F4A-4C93-8E67-7A1D90F3C2B4}
        const KEY: GUID = GUID::from_u128(0x5b0d8c1e_2f4a_4c93_8e67_7a1d90f3c2b4);
        let tag = Box::into_raw(Box::new(Tag {
            methods: Tag::METHODS,
            references: AtomicU32::new(1),
            shared,
            range,
        }));
        // SAFETY: a COM object (its methods come first) whose one reference
        // the wrapper takes over.
        let tag = unsafe { IUnknown::from_raw(tag.cast()) };
        // SAFETY: a plain call on a live buffer, which takes a reference of
        // its own.
        let tied = unsafe { buffer.SetPrivateDataInterface(&KEY, &tag) };
        if tied.is_err() {
            // The caller gives the range back.
            // SAFETY: ours alone: no one else was given it.
            drop(unsafe { Box::from_raw(tag.into_raw().cast::<Tag>()) });
        }
        tied
    }

    unsafe extern "system" fn query(
        this: *mut c_void,
        id: *const GUID,
        out: *mut *mut c_void,
    ) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        // SAFETY: the caller's pointers, per COM; a live tag.
        unsafe {
            if !id.is_null() && *id == IUnknown::IID {
                Tag::add_ref(this);
                *out = this;
                return S_OK;
            }
            *out = std::ptr::null_mut();
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live tag.
        unsafe { &*this.cast::<Tag>() }
            .references
            .fetch_add(1, Relaxed)
            + 1
    }

    /// Runs inside the host's destruction of the buffer, on any thread:
    /// bookkeeping alone ([`release`]).
    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live tag.
        let left = unsafe { &*this.cast::<Tag>() }
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            // SAFETY: the last reference: boxed by `tie`, freed once.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            release(slabs(tag.shared), tag.range, reuse());
        }
        left
    }
}

fn properties(shared: bool) -> D3D12_HEAP_PROPERTIES {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    };
    if shared {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        }
    }
}

/// A heap of [`HEAP`] bytes, with no lock held.
fn make_heap(shared: bool) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: properties(shared),
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(shared)].call_once(|| {
            tracing::warn!(error = ?made.err(), shared, "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || {
        if shared {
            "shared buffer copies".to_owned()
        } else {
            "GPU buffer copies".to_owned()
        }
    });
    tracing::debug!(shared, "host copies: a heap made for buffer copies");
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn fresh<H: Clone>() -> Mutex<Slabs<H>> {
        Mutex::new(Slabs::new())
    }

    fn counts<H>(slabs: &Mutex<Slabs<H>>) -> (u64, u64) {
        let slabs = lock(slabs);
        (
            slabs.counts.live.load(Relaxed),
            slabs.counts.kept.load(Relaxed),
        )
    }

    /// A range of `size` bytes, in a new heap `heap` if none has room.
    fn put<H: Clone>(
        slabs: &Mutex<Slabs<H>>,
        size: u64,
        reuse: bool,
        heap: H,
    ) -> Option<(H, Range, bool)> {
        place_owned(slabs, size, true, reuse, || Some(heap))
    }

    /// [`give_back`] counting the heaps that go.
    fn give<H: Clone>(slabs: &Mutex<Slabs<H>>, range: Range, reuse: bool) -> usize {
        let mut slabs = lock(slabs);
        slabs.give_back(range, reuse);
        slabs.drain().len()
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(!std::ptr::eq(slabs(true), slabs(false)));
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
        assert!(buffer(0, true, |_, _| unreachable!()).is_none());
        assert!(buffer(LARGEST + 1, false, |_, _| unreachable!()).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib_and_zeroed() {
        for reuse in [true, false] {
            let slabs = fresh::<u32>();
            let (heap, a, stale) = put(&slabs, 1, reuse, 7).unwrap();
            assert_eq!(
                (heap, a, stale),
                (
                    7,
                    Range {
                        heap: 1,
                        at: 0,
                        bytes: ALIGN
                    },
                    false
                )
            );
            let (_, b, stale) =
                place_owned(&slabs, ALIGN + 1, true, reuse, || unreachable!()).unwrap();
            assert_eq!(
                (b, stale),
                (
                    Range {
                        heap: 1,
                        at: ALIGN,
                        bytes: 2 * ALIGN
                    },
                    false
                )
            );
            assert_eq!(counts(&slabs), (3 * ALIGN, HEAP));
            assert!(place_owned(&slabs, LARGEST + 1, true, reuse, || unreachable!()).is_none());
            assert!(place_owned(&slabs, 0, true, reuse, || unreachable!()).is_none());
        }
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(bytes_of(LARGEST), Some(LARGEST));
        assert_eq!(bytes_of(1), Some(ALIGN));
        assert_eq!(bytes_of(LARGEST + 1), None);
        assert_eq!(bytes_of(0), None);
    }

    #[test]
    fn a_range_given_back_is_used_again_and_said_to_be_stale() {
        let slabs = fresh::<u32>();
        let ranges: Vec<_> = (0..4)
            .map(|_| put(&slabs, ALIGN, true, 0).unwrap().1)
            .collect();
        // The middle two, in either order, join to one range.
        assert_eq!(give(&slabs, ranges[2], true), 0);
        assert_eq!(give(&slabs, ranges[1], true), 0);
        assert_eq!(lock(&slabs).heaps[&1].free.len(), 1);
        let (_, again, stale) =
            place_owned(&slabs, 2 * ALIGN, true, true, || unreachable!()).unwrap();
        assert_eq!((again.at, stale), (ALIGN, true));
        // Nothing is left there: the next goes where nothing was yet.
        let (_, next, stale) = place_owned(&slabs, ALIGN, true, true, || unreachable!()).unwrap();
        assert_eq!((next.at, stale), (4 * ALIGN, false));
        // A range given back is split for a smaller one.
        assert_eq!(give(&slabs, again, true), 0);
        let (_, small, stale) = place_owned(&slabs, ALIGN, true, true, || unreachable!()).unwrap();
        assert_eq!((small.at, stale), (ALIGN, true));
        assert_eq!(
            lock(&slabs).heaps[&1].free,
            BTreeMap::from([(2 * ALIGN, ALIGN)])
        );
    }

    #[test]
    fn ranges_given_back_join_with_both_neighbours() {
        let slabs = fresh::<u32>();
        let ranges: Vec<_> = (0..5)
            .map(|_| put(&slabs, ALIGN, true, 0).unwrap().1)
            .collect();
        for i in [1, 3, 2] {
            give(&slabs, ranges[i], true);
        }
        assert_eq!(
            lock(&slabs).heaps[&1].free,
            BTreeMap::from([(ALIGN, 3 * ALIGN)])
        );
    }

    #[test]
    fn without_reuse_a_range_is_never_placed_twice() {
        let slabs = fresh::<u32>();
        let ranges: Vec<_> = (0..4)
            .map(|_| put(&slabs, ALIGN, false, 0).unwrap().1)
            .collect();
        for range in ranges {
            give(&slabs, range, false);
        }
        // The heap is empty but for the spare it is (room for the largest
        // copy yet in the bytes never placed): the next copy goes past them.
        let (_, next, stale) = place_owned(&slabs, ALIGN, true, false, || unreachable!()).unwrap();
        assert_eq!((next.heap, next.at, stale), (1, 4 * ALIGN, false));
        // Once every byte was placed the heap is not placed in, however much
        // was given back.
        let rest = HEAP / ALIGN - 5;
        for _ in 0..rest {
            assert_eq!(put(&slabs, ALIGN, false, 0).unwrap().1.heap, 1);
        }
        let (_, two, stale) = put(&slabs, ALIGN, false, 9).unwrap();
        assert_eq!((two.heap, two.at, stale), (2, 0, false));
    }

    #[test]
    fn the_fullest_heap_is_filled_first_and_all_empty_heaps_but_one_go() {
        let slabs = fresh::<u32>();
        let mut heaps = 0;
        let mut ranges: Vec<_> = (0..3 * HEAP / LARGEST)
            .map(|_| {
                place_owned(&slabs, LARGEST, true, true, || {
                    heaps += 1;
                    Some(heaps)
                })
                .unwrap()
                .1
            })
            .collect();
        assert_eq!(counts(&slabs), (3 * HEAP, 3 * HEAP));
        // One copy fewer in the second, half of them in the third.
        let per_heap = (HEAP / LARGEST) as usize;
        for range in ranges.split_off(2 * per_heap + per_heap / 2) {
            assert_eq!(give(&slabs, range, true), 0);
        }
        let hole = ranges.remove(per_heap);
        assert_eq!(give(&slabs, hole, true), 0);
        // The hole of the second heap, which is fuller than the third.
        assert_eq!(
            place_owned(&slabs, LARGEST, true, true, || unreachable!())
                .unwrap()
                .1,
            hole
        );
        ranges.push(hole);
        let gone: usize = ranges
            .into_iter()
            .map(|range| give(&slabs, range, true))
            .sum();
        assert_eq!((gone, counts(&slabs)), (2, (0, HEAP)));
    }

    #[test]
    fn without_reuse_empty_heaps_go_but_one_with_room() {
        let slabs = fresh::<u32>();
        let mut heaps = 0;
        let mut make = || {
            heaps += 1;
            Some(heaps)
        };
        // Two heaps filled, a third with one copy.
        let mut ranges: Vec<_> = (0..2 * HEAP / LARGEST + 1)
            .map(|_| {
                place_owned(&slabs, LARGEST, true, false, &mut make)
                    .unwrap()
                    .1
            })
            .collect();
        assert_eq!(counts(&slabs), (2 * HEAP + LARGEST, 3 * HEAP));
        // The third is empty, with room: it stays. The others, used up, go.
        let last = ranges.pop().unwrap();
        assert_eq!(give(&slabs, last, false), 0);
        let gone: usize = ranges
            .into_iter()
            .map(|range| give(&slabs, range, false))
            .sum();
        assert_eq!((gone, counts(&slabs)), (2, (0, HEAP)));
        // It is placed in past what it held.
        let (_, next, stale) =
            place_owned(&slabs, LARGEST, true, false, || unreachable!()).unwrap();
        assert_eq!((next.heap, next.at, stale), (3, LARGEST, false));
    }

    #[test]
    fn a_heap_is_made_only_within_twice_the_copies_alive_and_the_slack() {
        assert!(may_grow(0, 0, ALIGN));
        assert!(may_grow(10 * HEAP, 20 * HEAP + SLACK - HEAP, 0));
        assert!(!may_grow(10 * HEAP, 20 * HEAP + SLACK, 0));
        assert!(!may_grow(0, u64::MAX, 0));
        assert!(may_grow(u64::MAX, 0, u64::MAX));
        // Heaps pinned by one copy each, the rest of their bytes placed once
        // (no reuse), stop growing at the bound: the heap after the fourth
        // is not made.
        let slabs = fresh::<u32>();
        let mut stopped = None;
        for heap in 1..=100u32 {
            let ranges: Vec<_> = (0..HEAP / ALIGN)
                .map_while(|_| {
                    place_owned(&slabs, ALIGN, true, false, || Some(heap)).map(|placed| placed.1)
                })
                .collect();
            if ranges.is_empty() {
                stopped = Some(heap);
                break;
            }
            assert_eq!(ranges.len() as u64, HEAP / ALIGN);
            for range in &ranges[1..] {
                give(&slabs, *range, false);
            }
        }
        assert_eq!(stopped, Some(5));
        assert_eq!(counts(&slabs), (4 * ALIGN, 4 * HEAP));
        assert!(place_owned(&slabs, LARGEST, true, false, || unreachable!()).is_none());
        // With their ranges used again those heaps have room.
        let (_, _, stale) = place_owned(&slabs, ALIGN, true, true, || unreachable!()).unwrap();
        assert!(stale);
    }

    /// A heap that says if it is released with the slabs' lock held.
    struct Probe(std::sync::Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);

    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(slabs) = self.0.upgrade() {
                assert!(
                    slabs.try_lock().is_ok(),
                    "heap released under the placement lock"
                );
                self.1.fetch_add(1, Relaxed);
            }
        }
    }

    /// A heap full and a second with two copies, of `Probe`s: their ranges.
    fn two_heaps(
        slabs: &Arc<Mutex<Slabs<Arc<Probe>>>>,
        released: &Arc<AtomicU64>,
    ) -> (Vec<Range>, Vec<Range>) {
        let make = || Some(Arc::new(Probe(Arc::downgrade(slabs), released.clone())));
        let mut ranges: Vec<_> = (0..HEAP / LARGEST + 2)
            .map(|_| place_owned(slabs, LARGEST, true, true, make).unwrap().1)
            .collect();
        let second = ranges.split_off((HEAP / LARGEST) as usize);
        assert_eq!((ranges[0].heap, second[0].heap), (1, 2));
        (ranges, second)
    }

    #[test]
    fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
        for grow in [true, false] {
            let slabs = Arc::new(fresh::<Arc<Probe>>());
            let released = Arc::new(AtomicU64::new(0));
            let (first, second) = two_heaps(&slabs, &released);
            // The second heap empties, then the first: that one goes, the
            // other staying for the next copies. It waits, as when the
            // host's callback gives its range back.
            for range in second.into_iter().chain(first) {
                release(&slabs, range, true);
            }
            assert_eq!((released.load(Relaxed), lock(&slabs).gone.len()), (0, 1));
            // The second is empty with room: fill it, so that the next
            // placement asks for a heap.
            while lock(&slabs).take(LARGEST, true).is_some() {}
            let next = place_owned(&slabs, LARGEST, true, true, || {
                assert!(
                    slabs.try_lock().is_ok(),
                    "a heap made under the placement lock"
                );
                grow.then(|| Arc::new(Probe(Arc::downgrade(&slabs), released.clone())))
            });
            // The first heap was dropped by that, with the lock let go.
            assert_eq!(released.load(Relaxed), 1);
            assert_eq!(next.is_some(), grow);
            assert_eq!(lock(&slabs).heaps.len(), 1 + usize::from(grow));
            assert!(lock(&slabs).gone.is_empty());
            assert_eq!(counts(&slabs).1, (1 + u64::from(grow)) * HEAP);
        }
    }

    #[test]
    fn a_heap_freed_in_the_hosts_callback_is_dropped_by_the_next_placement_outside_the_lock() {
        let slabs = Arc::new(fresh::<Arc<Probe>>());
        let released = Arc::new(AtomicU64::new(0));
        let (first, second) = two_heaps(&slabs, &released);
        for range in second.into_iter().chain(first) {
            release(&slabs, range, true);
        }
        // Not dropped by the callback's path: waiting, and still kept.
        assert_eq!(released.load(Relaxed), 0);
        assert_eq!(lock(&slabs).gone.len(), 1);
        assert_eq!(counts(&slabs), (0, 2 * HEAP));
        let next = place_owned(&slabs, LARGEST, true, true, || unreachable!()).unwrap();
        assert_eq!(released.load(Relaxed), 1);
        assert!(lock(&slabs).gone.is_empty());
        assert_eq!(counts(&slabs), (LARGEST, HEAP));
        // The spare is the one placed in.
        assert_eq!(next.1.heap, 2);
    }

    #[test]
    fn a_buffer_not_made_gives_its_range_back_and_drops_the_heap_that_goes_outside_the_lock() {
        let slabs = Arc::new(fresh::<Arc<Probe>>());
        let released = Arc::new(AtomicU64::new(0));
        let (first, second) = two_heaps(&slabs, &released);
        for range in second {
            release(&slabs, range, true);
        }
        let (last, rest) = first.split_last().unwrap();
        for range in rest {
            release(&slabs, *range, true);
        }
        assert_eq!(released.load(Relaxed), 0);
        give_back(&slabs, *last, true);
        assert_eq!(released.load(Relaxed), 1);
        assert_eq!(counts(&slabs), (0, HEAP));
    }

    #[test]
    fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
        let slabs = fresh::<u32>();
        let old: Vec<_> = (0..HEAP / LARGEST)
            .map(|_| put(&slabs, LARGEST, true, 1).unwrap().1)
            .collect();
        assert!(place_owned(&slabs, ALIGN, true, true, || None).is_none());
        assert_eq!(counts(&slabs), (HEAP, HEAP));
        let new = put(&slabs, ALIGN, true, 2).unwrap();
        assert_eq!((new.0, new.1.heap, new.1.at), (2, 2, 0));
        assert_eq!(counts(&slabs), (HEAP + ALIGN, 2 * HEAP));
        // The old heap empties, and the other is not: it is the spare.
        let gone: usize = old.into_iter().map(|range| give(&slabs, range, true)).sum();
        assert_eq!((gone, counts(&slabs)), (0, (ALIGN, 2 * HEAP)));
        assert_eq!(give(&slabs, new.1, true), 1);
        assert_eq!(counts(&slabs), (0, HEAP));
    }

    #[test]
    fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
        let slabs = fresh::<u32>();
        assert!(place_owned(&slabs, ALIGN, false, true, || unreachable!()).is_none());
        assert_eq!(counts(&slabs), (0, 0));
        assert!(lock(&slabs).heaps.is_empty());
        assert!(place_owned(&slabs, ALIGN, true, true, || None).is_none());
        let a = put(&slabs, ALIGN, true, 1).unwrap();
        assert!(place_owned(&slabs, ALIGN, false, true, || unreachable!()).is_none());
        let b = place_owned(&slabs, ALIGN, true, true, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1.at, b.0, b.1.at), (1, 0, 1, ALIGN));
        assert_eq!(counts(&slabs), (2 * ALIGN, HEAP));
    }

    /// Places `copies` of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), checking that no two alive share a byte, and
    /// after each that the heaps kept stay within twice the most copies alive
    /// so far, the slack and the heap being filled. Returns the copies left to
    /// commit, and the bytes of copies alive and of heaps kept at the end.
    fn churn(copies: u32, reuse: bool, life: impl Fn(u32) -> Option<u32>) -> (u32, u64, u64) {
        let slabs = fresh::<u32>();
        let mut ending: BTreeMap<u32, Vec<Range>> = BTreeMap::new();
        let mut taken = std::collections::HashSet::new();
        let (mut committed, mut most) = (0, 0);
        for n in 0..copies {
            for range in ending.remove(&n).into_iter().flatten() {
                assert!(taken.remove(&(range.heap, range.at)));
                give(&slabs, range, reuse);
            }
            match put(&slabs, ALIGN, reuse, n) {
                Some((_, range, stale)) => {
                    assert!(reuse || !stale);
                    assert!(
                        taken.insert((range.heap, range.at)),
                        "{range:?} placed twice"
                    );
                    if let Some(life) = life(n) {
                        ending.entry(n + life.max(1)).or_default().push(range);
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = counts(&slabs);
            assert_eq!(live, taken.len() as u64 * ALIGN);
            most = most.max(live);
            assert!(kept >= live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        let (live, kept) = counts(&slabs);
        (committed, live, kept)
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed, in the heaps of about two frames.
    #[test]
    fn short_lived_copies_need_few_heaps() {
        let (committed, _, kept) = churn(200_000, true, |n| Some(200 + n % 300));
        assert_eq!(committed, 0);
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Without reuse the same copies are all placed too, if in a heap or so
    /// more.
    #[test]
    fn short_lived_copies_are_all_placed_without_reuse() {
        let (committed, _, kept) = churn(200_000, false, |n| Some(200 + n % 300));
        assert_eq!(committed, 0);
        assert!(kept <= 4 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 20,000, spread: the heaps kept stay
    /// within the bound, with and without reuse.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        for reuse in [true, false] {
            let (committed, _, _) = churn(60_000, reuse, |n| {
                Some(n.wrapping_mul(2_654_435_761) % 20_000)
            });
            assert!(committed < 60_000);
        }
    }

    /// One copy in seven kept for good pinned every heap when ranges were
    /// never used again.
    #[test]
    fn copies_kept_for_good_leave_no_heap_half_empty() {
        let (committed, live, kept) =
            churn(200_000, true, |n| (!n.is_multiple_of(7)).then_some(300));
        assert_eq!(committed, 0);
        assert!(kept <= live + 2 * HEAP, "kept {kept} for {live}");
    }

    /// Without reuse the same copies pin every heap: past the bound the rest
    /// are committed on their own.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers_without_reuse() {
        let (committed, _, _) = churn(200_000, false, |n| (!n.is_multiple_of(7)).then_some(300));
        assert!(committed > 0, "committed {committed}");
    }

    /// A placed buffer's range is free once the host destroys the buffer, not
    /// before, and what is placed there again is said to be stale.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter; run alone"]
    fn the_host_gives_a_range_back_with_the_buffer() {
        let _one = HOST_SLAB_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let live = || bytes()[0];
        let before = live();
        let first = shadow_buffer(ALIGN, false).expect("a buffer");
        // (Another test may have left a range given back to be placed again.)
        assert_eq!(first.stale, first.clear.is_some());
        // SAFETY: a live buffer.
        let at = unsafe { first.buffer.GetGPUVirtualAddress() };
        let held = first.buffer.clone();
        drop(first);
        assert_eq!(live(), before + ALIGN, "still held");
        drop(held);
        assert_eq!(live(), before);
        let again = shadow_buffer(ALIGN, false).expect("a buffer");
        assert!(again.stale && again.clear.is_some());
        // SAFETY: a live buffer.
        assert_eq!(unsafe { again.buffer.GetGPUVirtualAddress() }, at);
    }
}
