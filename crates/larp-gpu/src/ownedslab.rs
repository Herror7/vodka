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
//! ([`Made::stale`]). A copy larger than [`LARGEST`] is committed as before,
//! and so is one whose heap or placement the host refuses.
//!
//! (Ranges were never used again before, and one copy kept its whole heap:
//! after minutes of play 704 MB of heaps held 392 MB of copies on a 6 GB
//! card. Free lists with the range tied to the buffer's life are from
//! larpcity/larp#3462.)
//!
//! A heap is made only while the heaps kept, with it, stay within twice the
//! copies alive and [`SLACK`] ([`may_grow`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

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

/// The bytes of copies placed and alive, and of the heaps kept for them.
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
    /// before.
    fn take(&mut self, bytes: u64) -> Option<(u64, bool)> {
        let free = self.free.iter().find(|&(_, &len)| len >= bytes).map(|(&at, &len)| (at, len));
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
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests), by a number no other heap has had.
struct Slabs<H> {
    counts: Counts,
    heaps: BTreeMap<u64, Slab<H>>,
    made: u64,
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
            counts: Counts { live: AtomicU64::new(0), kept: AtomicU64::new(0) },
            heaps: BTreeMap::new(),
            made: 0,
        }
    }

    /// A range for a buffer of `size` bytes, its heap, and whether a copy was
    /// there before; `make` makes a heap if none has room. `None` for a copy
    /// to commit on its own.
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, Range, bool)> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        // The fullest first: the emptiest are then left to empty.
        let mut fullest: Vec<(u64, u64)> = self.heaps.iter().map(|(&n, slab)| (slab.live, n)).collect();
        fullest.sort_unstable_by(|a, b| b.cmp(a));
        let found = fullest.into_iter().find_map(|(_, n)| {
            let slab = self.heaps.get_mut(&n)?;
            let (at, stale) = slab.take(bytes)?;
            Some((slab.heap.clone(), Range { heap: n, at, bytes }, stale))
        });
        let placed = match found {
            Some(placed) => placed,
            None => {
                if !may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), bytes) {
                    return None;
                }
                let heap = make()?;
                self.made += 1;
                self.heaps.insert(
                    self.made,
                    Slab { heap: heap.clone(), fresh: bytes, free: BTreeMap::new(), live: bytes },
                );
                self.counts.kept.fetch_add(HEAP, Relaxed);
                (heap, Range { heap: self.made, at: 0, bytes }, false)
            }
        };
        self.counts.live.fetch_add(bytes, Relaxed);
        Some(placed)
    }

    /// The buffer in `range` is gone. The heap, if it is to go with it: the
    /// caller drops it with the lock let go (its release waits in the driver).
    fn give_back(&mut self, range: Range) -> Option<H> {
        let slab = self.heaps.get_mut(&range.heap)?;
        slab.give_back(range.at, range.bytes);
        let empty = slab.live == 0;
        self.counts.live.fetch_sub(range.bytes, Relaxed);
        // One empty heap stays, for the next copies.
        if !empty || self.heaps.values().filter(|slab| slab.live == 0).count() < 2 {
            return None;
        }
        self.counts.kept.fetch_sub(HEAP, Relaxed);
        self.heaps.remove(&range.heap).map(|slab| slab.heap)
    }
}

// The two heap types have different budgets and mapping requirements.
// Do not let system memory occupancy prevent a VRAM allocation or vice
// versa.
static SLABS: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new());
static SHARED: Mutex<Slabs<ID3D12Heap>> = Mutex::new(Slabs::new());
// Resource private-data callbacks may run under driver locks. They must not
// acquire SLABS/SHARED: placement can hold those while CreateHeap enters the
// driver. This queue's lock is never held across an allocator or D3D12 call.
static RETURNED: Mutex<Vec<(bool, Range)>> = Mutex::new(Vec::new());
static RETURNS_PENDING: AtomicBool = AtomicBool::new(false);

/// Reclaims ranges whose resource has been destroyed, outside driver callbacks.
/// Also called by the periodic sweep so fully idle heaps do not await a new
/// allocation before being released.
pub(crate) fn reap() {
    if !RETURNS_PENDING.swap(false, Ordering::AcqRel) {
        return;
    }
    let returned = std::mem::take(&mut *RETURNED.lock().unwrap_or_else(|e| e.into_inner()));
    for (shared, range) in returned {
        give_back(shared, range);
    }
}

fn slabs(shared: bool) -> std::sync::MutexGuard<'static, Slabs<ID3D12Heap>> {
    if shared { &SHARED } else { &SLABS }.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes of copies placed in the card's heaps, and of those heaps.
#[cfg(test)]
pub(crate) fn bytes() -> [u64; 2] {
    reap();
    let slabs = slabs(false);
    [slabs.counts.live.load(Relaxed), slabs.counts.kept.load(Relaxed)]
}

/// [`LARGEST`] zeroed bytes in the card's memory, which nothing writes: what
/// a range used again is cleared from.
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
}

/// A buffer of `size` bytes that `make` places in the heap and at the offset
/// it is given, in the PC's memory (`shared`) or the card's. `None` for a
/// copy to commit on its own.
pub(crate) fn buffer(
    size: u64,
    shared: bool,
    make: impl FnOnce(&ID3D12Heap, u64) -> Option<ID3D12Resource>,
) -> Option<Made> {
    reap();
    // What clears a range used again must be there before one is.
    if !shared {
        zeros()?;
    }
    let (heap, range, stale) = slabs(shared).place(size, || make_heap(shared))?;
    let Some(buffer) = make(&heap, range.at) else {
        give_back(shared, range);
        return None;
    };
    if let Err(error) = Tag::tie(&buffer, shared, range) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%error, "host copies: a buffer could not be tied to its range: made on its own (said once)"));
        drop(buffer);
        give_back(shared, range);
        return None;
    }
    Some(Made { buffer, stale })
}

fn give_back(shared: bool, range: Range) {
    let gone = slabs(shared).give_back(range);
    drop(gone);
}

/// Adapted from larpcity/larp#5400.
pub(crate) fn shadow_buffer(size: u64, shared: bool) -> Option<Made> {
    static ON: OnceLock<bool> = OnceLock::new();
    if size == 0 || size > LARGEST || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_SLABS", "pool small shadow buffers") {
        return None;
    }
    let host = crate::host::host()?;
    let made = buffer(size, shared, |heap, at| host.uav_buffer_from(heap, at, size))?;
    crate::host::note_buffer(if shared { "shared" } else { "unordered access" }, &made.buffer, size);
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
    const METHODS: &'static Methods = &Methods { query: Tag::query, add_ref: Tag::add_ref, release: Tag::release };

    fn tie(buffer: &ID3D12Resource, shared: bool, range: Range) -> windows::core::Result<()> {
        // {5B0D8C1E-2F4A-4C93-8E67-7A1D90F3C2B4}
        const KEY: GUID = GUID::from_u128(0x5b0d8c1e_2f4a_4c93_8e67_7a1d90f3c2b4);
        let tag = Box::into_raw(Box::new(Tag { methods: Tag::METHODS, references: AtomicU32::new(1), shared, range }));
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

    unsafe extern "system" fn query(this: *mut c_void, id: *const GUID, out: *mut *mut c_void) -> HRESULT {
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
        unsafe { &*this.cast::<Tag>() }.references.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live tag.
        let left = unsafe { &*this.cast::<Tag>() }.references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: boxed by `tie`, freed once.
            let tag = unsafe { Box::from_raw(this.cast::<Tag>()) };
            // No allocator lock or D3D12 release from inside a resource's
            // destruction callback. A later placement/sweep reclaims it.
            RETURNED.lock().unwrap_or_else(|e| e.into_inner()).push((tag.shared, tag.range));
            RETURNS_PENDING.store(true, Ordering::Release);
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
        D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
    }
}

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
    crate::host::name(&heap, || if shared { "shared buffer copies".to_owned() } else { "GPU buffer copies".to_owned() });
    tracing::debug!(shared, "host copies: a heap made for buffer copies");
    Some(heap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn destruction_callback_does_not_wait_for_the_placement_lock() {
        // An unknown heap number leaves the real allocator unchanged when
        // this synthetic callback is reaped. No D3D12 adapter is required.
        let tag = Box::into_raw(Box::new(Tag {
            methods: Tag::METHODS,
            references: AtomicU32::new(1),
            shared: false,
            range: Range { heap: u64::MAX, at: 0, bytes: ALIGN },
        })) as usize;
        let held = slabs(false);
        let (sent, answer) = std::sync::mpsc::channel();
        let release = std::thread::spawn(move || {
            // SAFETY: the synthetic tag's unique reference, made above.
            let count = unsafe { Tag::release(tag as *mut c_void) };
            sent.send(count).unwrap();
        });
        let result = answer.recv_timeout(std::time::Duration::from_secs(2));
        drop(held);
        release.join().unwrap();
        reap();
        assert_eq!(result.unwrap(), 0, "a driver callback must not wait for placement");
    }

    fn counts<H>(slabs: &Slabs<H>) -> (u64, u64) {
        (slabs.counts.live.load(Relaxed), slabs.counts.kept.load(Relaxed))
    }

    #[test]
    fn shared_placements_match_the_committed_buffer_mapping() {
        use windows::Win32::Graphics::Direct3D12::*;
        let shared = properties(true);
        assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
        assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
        assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
        assert!(shadow_buffer(0, true).is_none());
        assert!(shadow_buffer(LARGEST + 1, false).is_none());
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib_and_zeroed() {
        let mut slabs = Slabs::<u32>::new();
        let (heap, a, stale) = slabs.place(1, || Some(7)).unwrap();
        assert_eq!((heap, a, stale), (7, Range { heap: 1, at: 0, bytes: ALIGN }, false));
        let (_, b, stale) = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((b, stale), (Range { heap: 1, at: ALIGN, bytes: 2 * ALIGN }, false));
        assert_eq!(counts(&slabs), (3 * ALIGN, HEAP));
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        assert!(slabs.place(0, || unreachable!()).is_none());
    }

    #[test]
    fn a_range_given_back_is_used_again_and_said_to_be_stale() {
        let mut slabs = Slabs::<u32>::new();
        let ranges: Vec<_> = (0..4).map(|_| slabs.place(ALIGN, || Some(0)).unwrap().1).collect();
        // The middle two, in either order, join to one range.
        assert_eq!(slabs.give_back(ranges[2]), None);
        assert_eq!(slabs.give_back(ranges[1]), None);
        let (_, again, stale) = slabs.place(2 * ALIGN, || unreachable!()).unwrap();
        assert_eq!((again.at, stale), (ALIGN, true));
        // Nothing is left there: the next goes where nothing was yet.
        let (_, next, stale) = slabs.place(ALIGN, || unreachable!()).unwrap();
        assert_eq!((next.at, stale), (4 * ALIGN, false));
    }

    #[test]
    fn the_fullest_heap_is_filled_first_and_all_empty_heaps_but_one_go() {
        let mut slabs = Slabs::<u32>::new();
        let mut heaps = 0;
        let mut ranges: Vec<_> = (0..3 * HEAP / LARGEST)
            .map(|_| {
                slabs.place(LARGEST, || { heaps += 1; Some(heaps) }).unwrap().1
            })
            .collect();
        assert_eq!(counts(&slabs), (3 * HEAP, 3 * HEAP));
        // One copy fewer in the second, half of them in the third.
        let per_heap = (HEAP / LARGEST) as usize;
        for range in ranges.split_off(2 * per_heap + per_heap / 2) {
            assert_eq!(slabs.give_back(range), None);
        }
        let hole = ranges.remove(per_heap);
        assert_eq!(slabs.give_back(hole), None);
        assert_eq!(slabs.place(LARGEST, || unreachable!()).unwrap().1, hole);
        ranges.push(hole);
        let gone = ranges.into_iter().filter_map(|range| slabs.give_back(range)).count();
        assert_eq!((gone, counts(&slabs)), (2, (0, HEAP)));
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), checking that no two alive share a byte.
    /// Returns the copies left to commit, and the bytes of copies alive and
    /// of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u64, u64) {
        let mut slabs = Slabs::<u32>::new();
        let mut ending: BTreeMap<u32, Vec<Range>> = BTreeMap::new();
        let mut taken = std::collections::HashSet::new();
        let mut committed = 0;
        for n in 0..200_000u32 {
            for range in ending.remove(&n).into_iter().flatten() {
                assert!(taken.remove(&(range.heap, range.at)));
                slabs.give_back(range);
            }
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, range, _)) => {
                    assert!(taken.insert((range.heap, range.at)), "{range:?} placed twice");
                    if let Some(life) = life(n) {
                        ending.entry(n + life.max(1)).or_default().push(range);
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = counts(&slabs);
            assert_eq!(live, taken.len() as u64 * ALIGN);
            assert!(kept >= live);
        }
        let (live, kept) = counts(&slabs);
        (committed, live, kept)
    }

    #[test]
    fn short_lived_copies_need_few_heaps() {
        let (committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!(committed, 0);
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// One copy in seven kept for good pinned every heap when ranges were
    /// never used again.
    #[test]
    fn copies_kept_for_good_leave_no_heap_half_empty() {
        let (committed, live, kept) = churn(|n| (!n.is_multiple_of(7)).then_some(300));
        assert_eq!(committed, 0);
        assert!(kept <= live + 2 * HEAP, "kept {kept} for {live}");
    }

    /// A placed buffer's range is free once the host destroys the buffer, not
    /// before, and what is placed there again is said to be stale.
    #[test]
    #[ignore = "requires a hardware D3D12 adapter; run alone"]
    fn the_host_gives_a_range_back_with_the_buffer() {
        let live = || bytes()[0];
        let before = live();
        let first = shadow_buffer(ALIGN, false).expect("a buffer");
        assert!(!first.stale);
        // SAFETY: a live buffer.
        let at = unsafe { first.buffer.GetGPUVirtualAddress() };
        let held = first.buffer.clone();
        drop(first);
        assert_eq!(live(), before + ALIGN, "still held");
        drop(held);
        assert_eq!(live(), before);
        let again = shadow_buffer(ALIGN, false).expect("a buffer");
        assert!(again.stale);
        // SAFETY: a live buffer.
        assert_eq!(unsafe { again.buffer.GetGPUVirtualAddress() }, at);
    }
}
