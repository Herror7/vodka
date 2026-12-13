//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Ahead of every host submission the copies queued so far go to the copy
//! queue (`crate::host`, `Host::copy_send`), and the submission's queue
//! waits for them (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyUp};
use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// `LARP_HEAP_DIRECT=1` (opt-in, default off): announcements written in place.
mod direct;

/// `LARP_HEAP_DIRECT`: whether the fed heap is asked for in card memory the
/// CPU maps ([`direct`]).
pub(crate) fn direct_wanted() -> bool {
    direct::wanted()
}

/// Whether the fed heap may be made in card memory the CPU maps
/// ([`direct::mapped_heap_allowed`]).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    direct::mapped_heap_allowed(upload_heaps)
}

/// A requested mapping must track submissions before its first fill too:
/// the execute guard always advances, even when there is no heap yet.
/// Once the heap is published we know whether mapping succeeded.
fn track_heap_cuts(requested: bool, heap: &OnceLock<Arc<Shadow>>) -> bool {
    requested && heap.get().is_none_or(|shadow| shadow.fed_mapping().is_some())
}

/// `Host::submit`, under the submission lock, right after its last take of
/// the queued copies ([`send`]) and of the buffer objects' uploads
/// (`crate::shadow::owned_sends`): host submission `number` is cut, and a
/// write in place decided from here on is first seen by the next one; waits
/// for the bytes of those decided before ([`direct`]).
/// Nothing with `LARP_HEAP_DIRECT` and `LARP_OBJECT_DIRECT` off (two loads).
pub(crate) fn cut(number: u64) {
    let heap = track_heap_cuts(direct::wanted(), &FED);
    let obj = crate::bufobj::direct_wanted();
    if !heap && !obj {
        return;
    }
    // The heap's cut, under the feed's lock while heap-direct writes are
    // decided there (without them the numbering alone still moves, as
    // before, since object-direct stamps read it).
    let epoch = if heap {
        let _feed = feed();
        direct::cut_locked(number)
    } else {
        direct::cut_locked(number)
    };
    // P2: a second epoch bump serialized against object-direct closes (under
    // `OWNED_SENDS`), so the waits below cannot miss one in flight.
    let obj_epoch = if obj { Some(crate::shadow::cut_objdirect_epoch()) } else { None };
    direct::wait_written(epoch);
    if let Some(obj_epoch) = obj_epoch {
        direct::wait_written(obj_epoch);
    }
}

/// Submission `number`'s lists were handed to the card (`Host::submit`,
/// right after `send_groups` / `send_lists`, on every path past [`cut`]
/// via a guard): closes the post-cut window ([`direct`]).
pub(crate) fn executed(number: u64) {
    direct::executed(number);
}

/// Whether a cut submission has not been handed to the card yet: writes in
/// place must fall back to their queued copies meanwhile ([`direct`]).
pub(crate) fn post_cut() -> bool {
    direct::post_cut()
}

/// The cut's second epoch bump for object-direct closes
/// (`crate::shadow`, which holds `OWNED_SENDS` across it).
pub(crate) fn bump_direct_epoch() -> u64 {
    direct::bump_epoch_locked()
}

/// An object-direct close enters the shared write epoch: `n` writes decided
/// (call with `OWNED_SENDS` held, before dropping it).
pub(crate) fn direct_write_enter(n: usize) -> u64 {
    direct::writing(n)
}

/// The `n` writes of `epoch` entered by [`direct_write_enter`] have landed.
pub(crate) fn direct_write_done(epoch: u64, n: usize) {
    direct::written(epoch, n)
}

/// The newest host submission past its cut ([`cut`]): a write in place now
/// is first seen by the next one.
pub(crate) fn direct_cut() -> u64 {
    direct::cut_now()
}

/// The rule of a write in place ([`direct`]), for the buffer objects'
/// (`crate::shadow`, `LARP_OBJECT_DIRECT`): marks `copy` and `direct`
/// against the submissions finished and cut.
pub(crate) fn direct_may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    direct::may_write(copy, direct, finished, cut)
}

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
struct Queued {
    /// Its place among all copies queued, whichever shard queued it
    /// ([`SEQ`]): copies go to the card in this order.
    seq: u64,
    buffer: ID3D12Resource,
    offset: u64,
    arena: Option<usize>,
    /// Mapped address at the start of this piece, writable under the feed
    /// lock only while the copy is still queued.
    data: usize,
    at: u64,
    len: u64,
    /// Number of staging cuts this copy holds.
    pieces: u32,
    /// Mapped bytes available through the end of the last cut's padding.
    room: u64,
}

/// A later upload can update the last staged snapshot in place if it
/// starts inside it or directly after it and fits its arena reservation
/// (`Staging::cut` rounds arena pieces to 16 bytes). A gap would copy
/// unannounced bytes over the card's data.
fn staged_offset(at: u64, len: u64, room: u64, next: u64, bytes: u64) -> Option<u64> {
    let offset = next.checked_sub(at)?;
    (offset <= len && bytes <= room - offset).then_some(offset)
}

/// Extending into staging padding bypasses push_queued. Protect the new
/// tail too, since its destination can be in the next 64 KiB stripe.
fn extend_staged(
    at: u64,
    len: &mut u64,
    room: u64,
    next: u64,
    bytes: u64,
    mark: impl FnOnce(usize, usize),
) -> Option<u64> {
    let offset = staged_offset(at, *len, room, next, bytes)?;
    let end = offset + bytes;
    if end > *len {
        mark((at + *len) as usize, (at + end) as usize);
        *len = end;
    }
    Some(offset)
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    #[allow(dead_code)]
    shadow: Arc<Shadow>,
}

/// Maximum announcement size buffered into cached RAM for coalescing before
/// upload staging (`heapfeed` small-write coalescer).
const SMALL_MAX: usize = 4096;
/// Default maximum byte gap between two small fed-heap writes that may be
/// bridged (from CPU title memory, only when outside `cards_own`) into a single
/// sequential staging write and `CopyBufferRegion`.
/// City-spin `LARP_CARD_TIMES` showed ~2,000–3,100 fed-heap copies/frame with
/// ~593 B average gap (`> 512 B`), stalling the graphics queue 0.73 ms behind
/// the copy queue; 2048 B + 1 MiB budget cuts copy-queue waits nearly in half.
const COALESCE_GAP: u64 = 2048;
/// Maximum cached-RAM scratch buffered before forcing a flush to upload staging.
const SCRATCH_CAP: usize = 4 << 20;
/// Maximum cached-RAM scratch buffered per shard between submissions before
/// falling back to the unlocked direct staging path for that piece.
const SHARD_SCRATCH_CAP: usize = 1 << 20;
/// Maximum length of a single coalesced upload span (caps both `block_buf` and
/// per-block upload staging allocation even under sparse 1-byte writes).
const MAX_SPAN_BYTES: u64 = 256 << 10;
/// Maximum total gap bytes bridged across one flush batch.
const MAX_BRIDGED_GAP_BYTES: u64 = 1024 << 10;

fn coalesce_gap() -> u64 {
    static GAP: OnceLock<u64> = OnceLock::new();
    *GAP.get_or_init(|| {
        std::env::var("LARP_HEAP_GAP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(COALESCE_GAP)
    })
}

fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_HEAP_COALESCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Common interface for snapshotted small writes (`SmallWrite` in the single-lock
/// feed and `ShardedSmallWrite` in the 8-shard path) so both share the exact
/// same coalescing and block-assembly logic.
trait SmallEntry: Copy {
    fn at(&self) -> u64;
    fn len(&self) -> u32;
    fn order_key(&self) -> u64;
}

/// A snapshotted small fed-heap write buffered in `Feed::scratch`.
/// Every entry has `len > 0`, so `scratch_off` is strictly monotonically
/// increasing in chronological capture order across partial flush retries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallWrite {
    at: u64,
    scratch_off: u32,
    len: u32,
}

impl SmallEntry for SmallWrite {
    #[inline]
    fn at(&self) -> u64 {
        self.at
    }
    #[inline]
    fn len(&self) -> u32 {
        self.len
    }
    #[inline]
    fn order_key(&self) -> u64 {
        u64::from(self.scratch_off)
    }
}

/// A snapshotted small fed-heap write buffered in a shard's cached-RAM scratch
/// buffer, tagged with its global [`SEQ`] number and owning shard index so
/// cross-shard coalescing preserves exact chronological last-writer-wins order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShardedSmallWrite {
    at: u64,
    seq: u64,
    scratch_off: u32,
    len: u16,
    shard: u8,
}

impl SmallEntry for ShardedSmallWrite {
    #[inline]
    fn at(&self) -> u64 {
        self.at
    }
    #[inline]
    fn len(&self) -> u32 {
        u32::from(self.len)
    }
    #[inline]
    fn order_key(&self) -> u64 {
        self.seq
    }
}

/// A coalesced `[start, end)` upload span referencing a contiguous slice
/// `writes[first..first + count]` inside the sorted `writes` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CoalescedBlock {
    start: u64,
    end: u64,
    first: usize,
    count: usize,
    has_overlap: bool,
}

/// Returns whether `[from, to)` intersects any sorted, disjoint range in `skip`.
fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Groups `writes` in-place into strictly disjoint coalesced `[start, end)`
/// blocks appended to `out`.
///
/// Strictly overlapping writes (`w.at < last.end`) always merge into the active
/// block so adjacent emitted blocks never overlap (preserving chronological
/// last-writer-wins across `copy_runs`). Touching writes merge while the span
/// stays within `max_span`. Gaps up to `max_gap` merge when `max_gap > 0`, the
/// title-memory gap `[heap_start + last.end, heap_start + w.at)` does not
/// intersect `cards_own`, the resulting span stays within `max_span`, and
/// cumulative bridged gap bytes stay within `max_total_gap` (reserving 25% of
/// `max_total_gap` for narrow `<= 64` B gaps so high-address pools are not
/// starved under large `max_gap`).
fn coalesce_spans_into<W: SmallEntry>(
    writes: &mut [W],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    out.clear();
    if writes.is_empty() {
        return;
    }
    writes.sort_unstable_by_key(|w| (w.at(), w.order_key()));
    let mut bridged_gap_total: u64 = 0;
    let large_gap_budget = (max_total_gap * 3) / 4;
    for (idx, &w) in writes.iter().enumerate() {
        let w_at = w.at();
        let w_end = w_at + u64::from(w.len());
        let merged = if let Some(last) = out.last_mut() {
            if w_at < last.end {
                if w_end > last.end {
                    last.end = w_end;
                }
                last.count += 1;
                last.has_overlap = true;
                true
            } else if w_at == last.end {
                if w_end - last.start <= max_span {
                    last.end = w_end;
                    last.count += 1;
                    true
                } else {
                    false
                }
            } else {
                let gap = w_at - last.end;
                let gap_cap = if gap <= 64 { max_total_gap } else { large_gap_budget };
                if max_gap > 0
                    && gap <= max_gap
                    && w_end - last.start <= max_span
                    && bridged_gap_total.saturating_add(gap) <= gap_cap
                {
                    let gap_from = heap_start.saturating_add(last.end as usize);
                    let gap_to = heap_start.saturating_add(w_at as usize);
                    if !intersects_sorted(gap_from, gap_to, cards_own) {
                        bridged_gap_total += gap;
                        last.end = w_end;
                        last.count += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !merged {
            out.push(CoalescedBlock { start: w_at, end: w_end, first: idx, count: 1, has_overlap: false });
        }
    }
    // Split any oversized overlap chain into strictly disjoint `<= max_span`
    // windows so `block_buf` and upload staging stay bounded while preserving
    // chronological last-writer-wins semantics across the shared `group`.
    let cap = max_span.max(1);
    if out.iter().any(|b| b.end - b.start > cap) {
        let mut split = Vec::with_capacity(out.len());
        for b in out.drain(..) {
            if b.end - b.start <= cap {
                split.push(b);
            } else {
                let mut cur = b.start;
                while cur < b.end {
                    let next = cur.saturating_add(cap).min(b.end);
                    split.push(CoalescedBlock {
                        start: cur,
                        end: next,
                        first: b.first,
                        count: b.count,
                        has_overlap: b.has_overlap,
                    });
                    cur = next;
                }
            }
        }
        *out = split;
    }
}

/// Assembles the exact bytes for coalesced block `[span_start, span_end)` into
/// `out`: scans `group` to fill uncovered gaps via `read_gap(heap_offset, dst)`
/// (only called for gaps verified outside `cards_own`, where title memory is
/// CPU-owned). Replay in chronological `order_key` order, clipping the
/// snapshotted writes to `[span_start, span_end)` so later
/// overlapping writes win byte-for-byte.
fn assemble_block_with<'a, W: SmallEntry>(
    span_start: u64,
    span_end: u64,
    group: &mut [W],
    out: &mut Vec<u8>,
    bytes_of: impl Fn(&W) -> &'a [u8],
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    let block_len = (span_end - span_start) as usize;
    out.resize(block_len, 0);
    // A pair covering this exact window needs neither a gap scan nor a sort.
    // Clipped pairs still go through the window replay below.
    if let [a, b] = group
        && a.at() == span_start
        && b.at() <= a.at() + u64::from(a.len())
        && (a.at() + u64::from(a.len())).max(b.at() + u64::from(b.len())) == span_end
    {
        let (older, newer) = if a.order_key() < b.order_key() { (a, b) } else { (b, a) };
        for w in [older, newer] {
            let dst = (w.at() - span_start) as usize;
            out[dst..dst + w.len() as usize].copy_from_slice(bytes_of(w));
        }
        return;
    }
    // Split windows share the whole address-sorted group. Only a small
    // write starting within SMALL_MAX bytes of the window can reach it
    // from the left. Keep the full group for retries and queue sequencing.
    debug_assert!(group.is_sorted_by_key(|w| w.at()));
    debug_assert!(group.iter().all(|w| w.len() as usize <= SMALL_MAX));
    let floor = span_start.saturating_sub(SMALL_MAX as u64);
    let first = if group.first().is_some_and(|w| w.at() < floor) {
        group.partition_point(|w| w.at() < floor)
    } else {
        0
    };
    let last = if group.last().is_some_and(|w| w.at() >= span_end) {
        group.partition_point(|w| w.at() < span_end)
    } else {
        group.len()
    };
    let more = last < group.len();
    let group = &mut group[first..last];
    // When address order is also capture order, fill gaps as we copy.
    // Otherwise discover gaps before replay changes the address order.
    let ordered = group.is_sorted_by_key(|w| w.order_key());
    let mut cursor = span_start;
    if !ordered {
        for w in group.iter() {
            let at = w.at();
            if at > cursor {
                read_gap(cursor, &mut out[(cursor - span_start) as usize..(at - span_start) as usize]);
            }
            cursor = cursor.max(at + u64::from(w.len()));
        }
        group.sort_unstable_by_key(|w| w.order_key());
    }
    for w in group.iter() {
        let a = w.at().max(span_start);
        let b = (w.at() + u64::from(w.len())).min(span_end);
        if a >= b {
            continue;
        }
        let dst = (a - span_start) as usize;
        if ordered {
            if a > cursor {
                read_gap(cursor, &mut out[(cursor - span_start) as usize..dst]);
            }
            cursor = cursor.max(b);
        }
        let trim = (a - w.at()) as usize;
        let len = (b - a) as usize;
        out[dst..dst + len].copy_from_slice(&bytes_of(w)[trim..trim + len]);
    }
    if cursor < span_end {
        read_gap(cursor, &mut out[(cursor - span_start) as usize..]);
    }
    // Restore address order for the next window even when the only
    // remaining bytes come from a write that straddles this boundary.
    if !ordered && (more || cursor > span_end) {
        group.sort_unstable_by_key(|w| w.at());
    }
}

fn assemble_block(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    scratch: &[u8],
    out: &mut Vec<u8>,
    read_gap: impl FnMut(u64, &mut [u8]),
) {
    assemble_block_with(
        span_start,
        span_end,
        group,
        out,
        |w| &scratch[w.scratch_off as usize..w.scratch_off as usize + w.len as usize],
        read_gap,
    );
}

/// Compacts `scratch` in-place to retain only the bytes referenced by `pending`,
/// preserving chronological `scratch_off` ordering.
fn compact_pending_writes(pending: &mut [SmallWrite], scratch: &mut Vec<u8>) {
    if pending.is_empty() {
        scratch.clear();
        return;
    }
    pending.sort_unstable_by_key(|w| w.scratch_off);
    let mut new_off = 0usize;
    for w in pending.iter_mut() {
        let old_off = w.scratch_off as usize;
        let len = w.len as usize;
        if old_off != new_off {
            scratch.copy_within(old_off..old_off + len, new_off);
        }
        w.scratch_off = new_off as u32;
        new_off += len;
    }
    scratch.truncate(new_off);
}

/// Returns whether a direct write `[rel_from, rel_to)` intersects any buffered
/// small write or lies within `pad` bytes of one (which could be bridged during
/// coalescing). `[min_at, max_end)` is the bounding envelope of `pending`.
fn pending_conflicts(
    pending: &[SmallWrite],
    min_at: u64,
    max_end: u64,
    rel_from: u64,
    rel_to: u64,
    pad: u64,
) -> bool {
    let lo = rel_from.saturating_sub(pad);
    let hi = rel_to.saturating_add(pad);
    if lo >= max_end || hi <= min_at {
        return false;
    }
    // The exact bounds are maintained on insert and rebuilt after a
    // partial flush. Each endpoint belongs to a nonempty pending write.
    // Only a query strictly inside the envelope could be in a hole.
    if lo <= min_at || hi >= max_end {
        return !pending.is_empty();
    }
    pending.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo)
}

/// Keeps the unflushed bytes, including the tail of a split overlap group.
fn retain_unflushed_writes(writes: &mut Vec<SmallWrite>, first: usize, start: u64) {
    writes.drain(..first);
    writes.retain_mut(|write| {
        if write.at + u64::from(write.len) <= start {
            return false;
        }
        if write.at < start {
            let trim = (start - write.at) as u32;
            write.at = start;
            write.scratch_off += trim;
            write.len -= trim;
        }
        true
    });
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
struct Feed {
    heap: Option<Heap>,
    /// Announcements before the heap was published. The unlocked first
    /// fill must be discarded if even one was dropped during its read.
    before_fill: u64,
    /// `LARP_HEAP_DIRECT`: where the CPU maps the card buffer, when
    /// announcements are written in place ([`direct`]); 0 otherwise.
    direct: usize,
    queued: Vec<Queued>,
    pending_small: Vec<SmallWrite>,
    pending_min_at: u64,
    pending_max_end: u64,
    coalesced_blocks: Vec<CoalescedBlock>,
    scratch: Vec<u8>,
    block_buf: Vec<u8>,
    staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    follow: Follow,
}

static FEED: Mutex<Feed> = Mutex::new(EMPTY_FEED);

const EMPTY_FEED: Feed = Feed {
    heap: None,
    before_fill: 0,
    direct: 0,
    queued: Vec::new(),
    pending_small: Vec::new(),
    pending_min_at: u64::MAX,
    pending_max_end: 0,
    coalesced_blocks: Vec::new(),
    scratch: Vec::new(),
    block_buf: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
};

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Releases idle upload arenas of the feed and of its shards ([`shards`]).
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let mut released = match FEED.try_lock() {
        Ok(mut feed) => feed.staging.trim(finished, now).len(),
        Err(_) => return,
    };
    for shard in shards() {
        if let Ok(mut shard) = shard.try_lock() {
            released += shard.staging.trim(finished, now).len();
        }
    }
    if let Ok(mut sc) = SUBMIT_COALESCE.try_lock() {
        released += sc.staging.trim(finished, now).len();
    }
    if released != 0 {
        tracing::debug!(arenas = released, "fed graphics heap: released idle upload arenas");
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// fill publishes the end last. Seeing a nonzero end must precede reading
// the base used to convert a title address to a GPU buffer offset.
#[inline]
fn published_range(range: &[AtomicU64; 2]) -> (usize, usize) {
    let end = range[1].load(Ordering::Acquire);
    if end == 0 {
        return (0, 0);
    }
    (range[0].load(Ordering::Relaxed) as usize, end as usize)
}

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
fn take(src: usize, dst: *mut u8, len: usize) {
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    count(FAULTED, 1);
    // SAFETY: `dst` is a private staging range or an exclusively owned
    // mapped destination of `len` bytes. Zero-initialize before forming
    // `&mut [u8]` so callers may pass uninitialized scratch capacity.
    unsafe {
        std::ptr::write_bytes(dst, 0, len);
        let into = std::slice::from_raw_parts_mut(dst, len);
        if !crate::host::read_title(src as *const u8, into) {
            into.fill(0);
        }
    }
}

/// Appends `len` bytes of title memory at `src` into `scratch` without
/// zero-filling the newly reserved tail first, returning the start offset.
#[inline]
fn append_taken(scratch: &mut Vec<u8>, src: usize, len: usize) -> usize {
    let off = scratch.len();
    scratch.reserve(len);
    // SAFETY: `reserve(len)` guarantees at least `len` spare bytes at `off`,
    // and `take` always initializes all `len` bytes before `set_len`.
    unsafe {
        let dst = scratch.as_mut_ptr().add(off);
        take(src, dst, len);
        scratch.set_len(off + len);
    }
    off
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    fn reset_pending_bounds(&mut self) {
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
    }

    fn recompute_pending_bounds(&mut self) {
        self.reset_pending_bounds();
        for w in &self.pending_small {
            self.pending_min_at = self.pending_min_at.min(w.at);
            self.pending_max_end = self.pending_max_end.max(w.at + u64::from(w.len));
        }
    }

    /// Flushes `pending_small` into `self.queued` as coalesced sequential
    /// upload-staging writes. Returns `Err(want)` if upload staging needs a new
    /// buffer; remaining blocks stay in `pending_small` to resume on retry.
    fn flush_pending(&mut self, made: &mut Option<Made>) -> Result<(), Want> {
        if self.pending_small.is_empty() {
            return Ok(());
        }
        let Some(heap) = &self.heap else {
            self.pending_small.clear();
            self.reset_pending_bounds();
            self.scratch.clear();
            return Ok(());
        };
        let heap_start = heap.start;
        let check_active = {
            #[cfg(feature = "diagnostics")]
            {
                self.model.is_some()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                false
            }
        };
        // Keep gap bridging disabled while `cards_own` is empty (before the first
        // frame-heap flip registers GPU-written heaps 4 & 5) or when LARP_HEAP_CHECK=1
        // is active, so CPU-side gap reads can never overwrite GPU-owned ranges.
        let max_gap = if self.cards_own.is_empty() || check_active { 0 } else { coalesce_gap() };
        let mut writes = std::mem::take(&mut self.pending_small);
        let mut blocks = std::mem::take(&mut self.coalesced_blocks);
        coalesce_spans_into(
            &mut writes,
            heap_start,
            &self.cards_own,
            max_gap,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
        );
        for block in &blocks {
            let block_len = (block.end - block.start) as usize;
            let piece = match self.staging.cut_from(block_len as u64, made) {
                Ok(p) => p,
                Err(want) => {
                    // Keep remaining un-flushed writes in `pending_small` so
                    // retrying after `want.make()` emits them in exact order.
                    retain_unflushed_writes(&mut writes, block.first, block.start);
                    compact_pending_writes(&mut writes, &mut self.scratch);
                    self.pending_small = writes;
                    self.recompute_pending_bounds();
                    blocks.clear();
                    self.coalesced_blocks = blocks;
                    return Err(want);
                }
            };
            let data = piece.data;
            let group = &mut writes[block.first..block.first + block.count];
            if !block.has_overlap {
                // Non-overlapping writes are already sorted by `w.at`: stream
                // strictly sequentially into write-combined upload memory.
                let mut cursor = block.start;
                for w in group.iter() {
                    if w.at > cursor {
                        let gap_len = (w.at - cursor) as usize;
                        let dst_off = (cursor - block.start) as usize;
                        // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                        // written sequentially left-to-right.
                        take(heap_start + cursor as usize, unsafe { data.add(dst_off) }, gap_len);
                    }
                    let dst_off = (w.at - block.start) as usize;
                    let len = w.len as usize;
                    // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                    // written sequentially left-to-right.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.scratch.as_ptr().add(w.scratch_off as usize), data.add(dst_off), len);
                    }
                    cursor = w.at + u64::from(w.len);
                }
            } else {
                assemble_block(block.start, block.end, group, &self.scratch, &mut self.block_buf, |gap_at, dst| {
                    take(heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
                });
                // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                // written sequentially in one burst.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.block_buf.as_ptr(), data, block_len);
                }
            }
            self.push_queued(piece, block.start, block_len as u64);
        }
        writes.clear();
        if writes.capacity() > 65536 {
            writes.shrink_to(65536);
        }
        self.pending_small = writes;
        self.reset_pending_bounds();
        blocks.clear();
        if blocks.capacity() > 65536 {
            blocks.shrink_to(65536);
        }
        self.coalesced_blocks = blocks;
        self.scratch.clear();
        if self.scratch.capacity() > SCRATCH_CAP {
            self.scratch.shrink_to(SCRATCH_CAP / 2);
        }
        if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
            self.block_buf.clear();
            self.block_buf.shrink_to(65536);
        }
        Ok(())
    }

    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    fn push_queued(&mut self, piece: Piece, at: u64, len: u64) {
        let Piece { buffer, offset, data, arena } = piece;
        // An appended piece may cross into a new stripe. Mark every
        // piece, even if it won't get its own queue entry.
        if self.direct != 0 {
            direct::queued(at as usize, (at + len) as usize);
        }
        let room = if arena.is_some() { len.next_multiple_of(16) } else { len };
        let seq = next_seq();
        let merged = merge_if_next(&mut self.queued, seq, |q| q.seq, |prev| {
            if prev.buffer == buffer
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.room = prev.len + room;
                prev.len = merged_len;
                prev.pieces += 1;
                true
            } else {
                false
            }
        });
        if merged {
            return;
        }
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { seq, buffer, offset, arena, data: data as usize, at, len, pieces: 1, room });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>) -> Result<(), Want> {
        let byte_len = to - from;
        debug_assert!(byte_len > 0);
        if coalesce_on() && byte_len <= SMALL_MAX {
            if self.scratch.len() + byte_len > SCRATCH_CAP {
                self.flush_pending(made)?;
            }
            let scratch_off = append_taken(&mut self.scratch, from, byte_len);
            #[cfg(feature = "diagnostics")]
            if let Some(model) = &mut self.model {
                model[from - start..to - start].copy_from_slice(&self.scratch[scratch_off..scratch_off + byte_len]);
            }
            let at = (from - start) as u64;
            self.pending_min_at = self.pending_min_at.min(at);
            self.pending_max_end = self.pending_max_end.max(at + byte_len as u64);
            self.pending_small.push(SmallWrite {
                at,
                scratch_off: scratch_off as u32,
                len: byte_len as u32,
            });
            if self.pending_small.len() == 1 {
                QUEUED.store(true, Ordering::Release);
            }
            return Ok(());
        }
        // Preserve strict chronological ordering only when the direct large
        // write overlaps or lies within a bridgeable gap of buffered writes.
        let rel_from = (from - start) as u64;
        let rel_to = (to - start) as u64;
        let pad = if self.cards_own.is_empty() { 0 } else { coalesce_gap() };
        if !self.pending_small.is_empty()
            && pending_conflicts(
                &self.pending_small,
                self.pending_min_at,
                self.pending_max_end,
                rel_from,
                rel_to,
                pad,
            )
        {
            self.flush_pending(made)?;
        }
        let at = rel_from;
        let len = byte_len as u64;
        let extend = self.queued.last_mut().and_then(|last| {
            let offset = extend_staged(last.at, &mut last.len, last.room, at, len, direct::queued)?;
            Some((last.data + offset as usize) as *mut u8)
        });
        let data = if let Some(data) = extend {
            data
        } else {
            let piece = self.staging.cut_from(len, made)?;
            let data = piece.data;
            self.push_queued(piece, at, len);
            data
        };
        // With the check: take into the model first, then upload memory.
        // A queued snapshot remains private until send takes the feed lock.
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            return Ok(());
        }
        take(from, data, to - from);
        Ok(())
    }

    /// `LARP_HEAP_DIRECT`: title bytes `[from, to)` of the heap to be written
    /// in place into the card buffer, where [`direct::may`] allows it. The
    /// decision and the stripes' marks are made in this section of the
    /// feed's lock, so in order with the copies queued around it (never the
    /// shard path: announcements travel the feed's lock while in use); the bytes
    /// themselves are written by the caller once the lock is let go
    /// (`later`, counted in [`direct::writing`] so a cut waits for them).
    /// With the check they are written here, through the model. False: not
    /// taken (always, with the switch off); the caller queues the range.
    fn put_direct(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
        later: &mut Vec<(usize, *mut u8, usize)>,
    ) -> Result<bool, Want> {
        if self.direct == 0 {
            return Ok(false);
        }
        // Buffered small writes hold older bytes: queue them first (marked
        // pending, so `may` below holds the stripe if they overlap).
        self.flush_pending(made)?;
        if !direct::may(from - start, to - start) {
            return Ok(false);
        }
        let dst = (self.direct + (from - start)) as *mut u8;
        direct::wrote(from - start, to - start);
        // With the check: take into the model first, then the card buffer
        // (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `dst` maps `to - from` bytes of the card buffer (the
            // heap's range lies in it), apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), dst, to - from) };
            return Ok(true);
        }
        later.push((from, dst, to - from));
        Ok(true)
    }
}

/// Cache-line-isolated counter for cross-shard copy ordering so hot `SEQ`
/// increments do not false-share with `QUEUED`, `RANGE` or `GENERATION`.
#[repr(align(64))]
struct AlignedU64(AtomicU64);

/// The order of every copy queued, across the feed and its shards.
static SEQ: AlignedU64 = AlignedU64(AtomicU64::new(0));

#[inline]
fn next_seq() -> u64 {
    SEQ.0.fetch_add(1, Ordering::Relaxed)
}

/// Merges a copy numbered `seq` into `queue`'s last copy (`merge`, which
/// changes it only when it returns true) when `seq` directly follows that
/// copy's number: a merged copy keeps the earlier number, so it may merge only
/// when no copy anywhere was numbered between the two.
fn merge_if_next<T>(queue: &mut [T], seq: u64, seq_of: impl Fn(&T) -> u64, merge: impl FnOnce(&mut T) -> bool) -> bool {
    match queue.last_mut() {
        Some(prev) if seq_of(prev) + 1 == seq => merge(prev),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Shards (larpcity/larp#3859). Each title thread announces through one shard
// of its own choosing (round robin at its first announcement): a lock, upload
// memory and a queue of its own, so title job threads announcing thousands of
// ranges a frame do not all contend on one global lock, and copies happen
// outside the shard lock.
// ---------------------------------------------------------------------------
const SHARDS_MADE: usize = 8;

struct Shard {
    staging: Staging,
    queued: Vec<Queued>,
    /// Small announcements (`<= SMALL_MAX`) snapshotted into cached RAM under
    /// this shard's uncontended lock, then coalesced across all shards at
    /// `send()` time into a handful of large sequential `CopyBufferRegion`s.
    pending_small: Vec<ShardedSmallWrite>,
    scratch: Vec<u8>,
    pending_min_at: u64,
    pending_max_end: u64,
    /// [`COUNTS`] of this shard's announcements, counted under its lock
    /// and folded into the frame line ([`line`]).
    counts: [u64; 2 * EVENTS + 6],
}

/// Submitter-side coalescer for sharded small writes (`written_sharded`).
/// Lives behind its own mutex so coalescing, gap bridging, and upload-staging
/// bursts run completely outside `FEED` and all 8 `Shard` locks.
struct SubmitCoalescer {
    staging: Staging,
    writes: Vec<ShardedSmallWrite>,
    overlap_writes: Vec<ShardedSmallWrite>,
    scratch_pool: Vec<Vec<u8>>,
    blocks: Vec<CoalescedBlock>,
    block_buf: Vec<u8>,
    skip_ranges: Vec<(usize, usize)>,
    conflict_seqs: Vec<u64>,
    queued_spans: Vec<(u64, u64, u64)>,
    cards_own_gen: u64,
    cards_own: Option<Arc<Vec<(usize, usize)>>>,
}

static SUBMIT_COALESCE: Mutex<SubmitCoalescer> = Mutex::new(SubmitCoalescer {
    staging: Staging::new("upload memory of the fed graphics heap (coalesced)", uploads_made),
    writes: Vec::new(),
    overlap_writes: Vec::new(),
    scratch_pool: Vec::new(),
    blocks: Vec::new(),
    block_buf: Vec::new(),
    skip_ranges: Vec::new(),
    conflict_seqs: Vec::new(),
    queued_spans: Vec::new(),
    cards_own_gen: 0,
    cards_own: None,
});

/// Merges `cards_own` with every large `queued` write's title-address span (and
/// any `extra` small-write spans) into sorted, disjoint non-bridgeable barrier
/// ranges in `out`. Passing `out` to `coalesce_spans_into` guarantees no bridged
/// gap can ever overwrite `cards_own` OR an adjacent large/overlapping write,
/// allowing full `COALESCE_GAP` coalescing even when large writes sit right next
/// to small writes.
fn build_skip_ranges(
    cards_own: &[(usize, usize)],
    heap_start: usize,
    queued: &[Queued],
    extra: &[ShardedSmallWrite],
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    out.extend_from_slice(cards_own);
    for q in queued {
        let a = heap_start.saturating_add(q.at as usize);
        let b = a.saturating_add(q.len as usize);
        if a < b {
            out.push((a, b));
        }
    }
    for w in extra {
        let a = heap_start.saturating_add(w.at as usize);
        let b = a.saturating_add(usize::from(w.len));
        if a < b {
            out.push((a, b));
        }
    }
    if out.len() <= 1 {
        return;
    }
    out.sort_unstable();
    let mut write = 0usize;
    for read in 1..out.len() {
        let (a, b) = out[read];
        if a <= out[write].1 {
            out[write].1 = out[write].1.max(b);
        } else {
            write += 1;
            out[write] = (a, b);
        }
    }
    out.truncate(write + 1);
}

/// Each queued copy is (start, exclusive end, sequence number). Keep the
/// actual queue in capture order and sort only the intersecting spans.
/// Partitions `writes` in-place into:
/// - `writes` (clean): small writes strictly disjoint from every large write in
///   `queued` AND from every write moved to `overlap_out`. These commute with
///   everything and coalesce in one pass with full `COALESCE_GAP` (using
///   `build_skip_ranges` to avoid bridging across `queued` or `overlap_out`).
/// - `overlap_out`: the rare small writes that literally overlap a large write
///   in `queued` (or another write in `overlap_out`), with the conflicting large
///   writes' sorted `seq` boundaries written to `conflict_seqs`.
fn partition_overlapping_small_writes(
    queued: impl Iterator<Item = (u64, u64, u64)>,
    writes: &mut Vec<ShardedSmallWrite>,
    small_min: u64,
    small_max: u64,
    overlap_out: &mut Vec<ShardedSmallWrite>,
    conflict_seqs: &mut Vec<u64>,
    spans: &mut Vec<(u64, u64, u64)>,
) {
    overlap_out.clear();
    conflict_seqs.clear();
    spans.clear();
    if writes.is_empty() {
        return;
    }
    for (lo, hi, seq) in queued {
        if lo < small_max && hi > small_min {
            spans.push((lo, hi, seq));
        }
    }
    if spans.is_empty() {
        return;
    }
    // A lone queued copy in a hole is cheaper to reject with one scan.
    if let &[(lo, hi, _)] = spans.as_slice()
        && !writes.iter().any(|w| w.at + u64::from(w.len) > lo && w.at < hi)
    {
        return;
    }
    // All copies cover the whole batch: no address sorting or copying needed.
    if spans.iter().all(|&(lo, hi, _)| lo <= small_min && hi >= small_max) {
        conflict_seqs.extend(spans.iter().map(|s| s.2));
        conflict_seqs.sort_unstable();
        conflict_seqs.dedup();
        std::mem::swap(writes, overlap_out);
        return;
    }
    writes.sort_unstable_by_key(|w| (w.at, w.seq));
    spans.sort_unstable_by_key(|s| s.0);
    let mut queued = spans.iter().peekable();
    let mut covered_to = 0;
    let mut clean = 0;
    let mut i = 0;
    while i < writes.len() {
        // Strict overlaps form a continuous component. Touching endpoints
        // alone must not move the next write into a different epoch.
        let first = i;
        let start = writes[i].at;
        let mut end = start + u64::from(writes[i].len);
        i += 1;
        while i < writes.len() && writes[i].at < end {
            end = end.max(writes[i].at + u64::from(writes[i].len));
            i += 1;
        }
        // A queued copy can meet many components. Record it once and
        // carry only the farthest end forward to the next component.
        while let Some(&(_, hi, seq)) = queued.next_if(|s| s.0 < end) {
            if hi > start {
                conflict_seqs.push(seq);
                covered_to = covered_to.max(hi);
            }
        }
        if start < covered_to {
            overlap_out.extend_from_slice(&writes[first..i]);
        } else if queued.peek().is_none() {
            // No remaining copy reaches this component or the sorted tail.
            if clean != first {
                writes.copy_within(first.., clean);
            }
            clean += writes.len() - first;
            break;
        } else {
            if clean != first {
                writes.copy_within(first..i, clean);
            }
            clean += i - first;
        }
    }
    writes.truncate(clean);
    conflict_seqs.sort_unstable();
    conflict_seqs.dedup();
}

/// Split windows are consecutive and share a complete group. Cache the
/// newest snapshot, not its index, because replay can reorder the group.
#[derive(Default)]
struct GroupSequence {
    first: usize,
    count: usize,
    latest: ShardedSmallWrite,
}

impl GroupSequence {
    fn latest(&mut self, first: usize, group: &[ShardedSmallWrite]) -> ShardedSmallWrite {
        if let [only] = group {
            return *only;
        }
        if self.first != first || self.count != group.len() {
            self.first = first;
            self.count = group.len();
            self.latest = *group.iter().max_by_key(|w| w.seq).expect("nonempty coalesced group");
        }
        self.latest
    }

    // Tequila v0.2.0 (#669). When the newest write covers this entire
    // window, copy from the shard directly and leave block_buf untouched.
    fn overlap_bytes<'a>(
        &mut self,
        block: &CoalescedBlock,
        group: &mut [ShardedSmallWrite],
        scratches: &'a [Vec<u8>],
        block_buf: &'a mut Vec<u8>,
        read_gap: impl FnMut(u64, &mut [u8]),
    ) -> (u64, &'a [u8]) {
        let latest = self.latest(block.first, group);
        if latest.at <= block.start && latest.at + u64::from(latest.len) >= block.end {
            let off = latest.scratch_off as usize + (block.start - latest.at) as usize;
            let len = (block.end - block.start) as usize;
            return (latest.seq, &scratches[usize::from(latest.shard)][off..off + len]);
        }
        assemble_block_with(
            block.start,
            block.end,
            group,
            block_buf,
            |w| &scratches[usize::from(w.shard)][w.scratch_off as usize..][..usize::from(w.len)],
            read_gap,
        );
        (latest.seq, block_buf)
    }
}

/// The full-coverage path can swap the clean and overlapping vectors.
/// Apply the same retention limit whichever vector received the burst.
fn clear_submit_batch<T>(batch: &mut Vec<T>) {
    batch.clear();
    if batch.capacity() > 65_536 {
        batch.shrink_to(65_536);
    }
}

/// Coalesces a batch of `ShardedSmallWrite`s (all lying within one conflict-free
/// epoch) into sequential upload-staging cuts appended to `queued`.
#[allow(clippy::too_many_arguments)]
fn flush_sharded_batch(
    writes: &mut [ShardedSmallWrite],
    scratches: &[Vec<u8>],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    number: u64,
    staging: &mut Staging,
    blocks: &mut Vec<CoalescedBlock>,
    block_buf: &mut Vec<u8>,
    queued: &mut Vec<Queued>,
    made: &mut Option<Made>,
) {
    if writes.is_empty() {
        return;
    }
    coalesce_spans_into(writes, heap_start, cards_own, max_gap, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, blocks);
    let mut sequence = GroupSequence::default();
    for block in blocks.iter() {
        let block_len = (block.end - block.start) as usize;
        let piece = loop {
            match staging.cut_from(block_len as u64, made) {
                Ok(p) => break p,
                Err(want) => {
                    drop(made.take());
                    match want.make() {
                        Some(m) => *made = Some(m),
                        None => {
                            no_upload_memory();
                            return;
                        }
                    }
                }
            }
        };
        let Piece { buffer, offset, data, arena } = piece;
        let group = &mut writes[block.first..block.first + block.count];
        let mut block_seq = 0;
        if !block.has_overlap {
            let mut cursor = block.start;
            for w in group.iter() {
                block_seq = block_seq.max(w.seq);
                if w.at > cursor {
                    let gap_len = (w.at - cursor) as usize;
                    let dst_off = (cursor - block.start) as usize;
                    // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                    // written sequentially left-to-right.
                    take(heap_start + cursor as usize, unsafe { data.add(dst_off) }, gap_len);
                }
                let dst_off = (w.at - block.start) as usize;
                let len = usize::from(w.len);
                let src = &scratches[usize::from(w.shard)];
                // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                // written sequentially left-to-right.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr().add(w.scratch_off as usize), data.add(dst_off), len);
                }
                cursor = w.at + u64::from(w.len);
            }
        } else {
            let (seq, bytes) = sequence.overlap_bytes(block, group, scratches, block_buf, |gap_at, dst| {
                take(heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
            });
            block_seq = seq;
            // SAFETY: data is a separate mapped upload of exactly block_len bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), data, block_len) };
        }
        staging.taken(arena, number);
        let len_u64 = block_len as u64;
        let room = if arena.is_some() { len_u64.next_multiple_of(16) } else { len_u64 };
        queued.push(Queued {
            seq: block_seq,
            buffer,
            offset,
            arena,
            data: data as usize,
            at: block.start,
            len: len_u64,
            pieces: 1,
            room,
        });
    }
    blocks.clear();
}

/// Writers of a shard still taking bytes, by the parity of their generation.
#[repr(align(128))]
struct ShardWriting([std::sync::atomic::AtomicUsize; 2]);

static SHARD_WRITING: [ShardWriting; MAX_SHARDS] =
    [const { ShardWriting([const { std::sync::atomic::AtomicUsize::new(0) }; 2]) }; MAX_SHARDS];
const MAX_SHARDS: usize = 32;

/// Whether [`CARDS_OWN`] holds any range: when not, an announcement skips it.
static CARDS_OWN_ANY: AtomicBool = AtomicBool::new(false);

fn shards() -> &'static [Mutex<Shard>] {
    static SHARDS: OnceLock<Box<[Mutex<Shard>]>> = OnceLock::new();
    SHARDS.get_or_init(|| {
        let n = SHARDS_MADE.min(MAX_SHARDS);
        tracing::info!(shards = n, "the fed graphics heap: announcements through shards of their own");
        (0..n)
            .map(|_| {
                Mutex::new(Shard {
                    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
                    queued: Vec::new(),
                    pending_small: Vec::new(),
                    scratch: Vec::new(),
                    pending_min_at: u64::MAX,
                    pending_max_end: 0,
                    counts: [0; 2 * EVENTS + 6],
                })
            })
            .collect()
    })
}

/// This thread's shard, and its index.
fn my_shard(shards: &'static [Mutex<Shard>]) -> (usize, &'static Mutex<Shard>) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    let i = MINE.with(|m| {
        if m.get() == usize::MAX {
            m.set(NEXT.fetch_add(1, Ordering::Relaxed));
        }
        m.get()
    });
    let i = i % shards.len();
    (i, &shards[i])
}

/// The card's own ranges as last told ([`cards_own`]), read without the feed's lock.
static CARDS_OWN: std::sync::RwLock<Option<Arc<Vec<(usize, usize)>>>> = std::sync::RwLock::new(None);

/// Moved each time [`CARDS_OWN`] changes (after it is written).
static CARDS_OWN_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `f` given [`CARDS_OWN`] as this thread last took it, refreshed when
/// [`CARDS_OWN_GEN`] has moved.
fn cards_own_mine<R>(f: impl FnOnce(Option<&[(usize, usize)]>) -> R) -> R {
    thread_local! {
        static MINE: std::cell::RefCell<(u64, Option<Arc<Vec<(usize, usize)>>>)> = const { std::cell::RefCell::new((0, None)) };
    }
    let generation = CARDS_OWN_GEN.load(Ordering::Acquire);
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != generation {
            m.1 = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner()).clone();
            m.0 = generation;
        }
        f(m.1.as_deref().map(Vec::as_slice))
    })
}

/// [`written`] through this thread's shard, the heap made (`[start, stop)`
/// already loaded from `RANGE` by [`written`], `stop != 0`, and `!direct::in_use()`):
/// false when the shards are off (the caller goes the feed's way).
fn written_sharded(address: usize, end: usize, start: usize, stop: usize, event: Event) -> bool {
    if !outside_lock() {
        return false;
    }
    let shards = shards();
    if shards.is_empty() {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if check_on() {
        return false;
    }
    // `LARP_HEAP_DIRECT`: the feed's lock orders every mark; a fill that landed
    // after the caller's check must not leave a shard-queued copy unmarked.
    if direct::in_use() {
        return false;
    }
    let (from, to) = (address.max(start), end.min(stop));
    if from >= to {
        return true;
    }
    // The usual case, no card's own range met: one piece, nothing allocated.
    let split = if CARDS_OWN_ANY.load(Ordering::Acquire) {
        cards_own_mine(|own| {
            let own = own?;
            let i = own.partition_point(|&(_, b)| b <= from);
            own.get(i).is_some_and(|&(a, _)| a < to).then(|| outside(from, to, own).into_iter().collect::<Vec<_>>())
        })
    } else {
        None
    };
    let single = [(from, to)];
    let pieces: &[(usize, usize)] = split.as_deref().unwrap_or(&single);
    let kept: usize = pieces.iter().map(|&(a, b)| b - a).sum();
    if kept < to - from {
        count(REFUSED, 1);
        count(REFUSED + 1, (to - from - kept) as u64);
    }
    let (index, shard) = my_shard(shards);
    let writing = &SHARD_WRITING[index].0;
    let coalesce = coalesce_on();
    let mut made: Option<Made> = None;
    let mut pending: [Option<Pending>; 4] = [const { None }; 4];
    let mut i = 0;
    while i < pieces.len() {
        let mut want = None;
        let mut n = 0;
        {
            let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
            while i < pieces.len() && n < pending.len() {
                let (a, b) = pieces[i];
                let byte_len = b - a;
                // Fast path: snapshot small writes directly into this shard's
                // cached-RAM scratch buffer under its uncontended lock — zero
                // write-combined stalls, zero `writers_done` waits, and full
                // cross-shard coalescing at `send()` time.
                if coalesce && byte_len <= SMALL_MAX && s.scratch.len() + byte_len <= SHARD_SCRATCH_CAP {
                    let scratch_off = append_taken(&mut s.scratch, a, byte_len);
                    let at = (a - start) as u64;
                    let seq = next_seq();
                    s.pending_min_at = s.pending_min_at.min(at);
                    s.pending_max_end = s.pending_max_end.max(at + byte_len as u64);
                    s.pending_small.push(ShardedSmallWrite {
                        at,
                        seq,
                        scratch_off: scratch_off as u32,
                        len: byte_len as u16,
                        shard: index as u8,
                    });
                    s.counts[2 * event as usize] += 1;
                    s.counts[2 * event as usize + 1] += byte_len as u64;
                    i += 1;
                    continue;
                }
                match s.staging.cut_from(byte_len as u64, &mut made) {
                    Ok(Piece { buffer, offset, data, arena }) => {
                        let generation = GENERATION.load(Ordering::Relaxed) & 1;
                        writing[generation].fetch_add(1, Ordering::AcqRel);
                        let (at, len) = ((a - start) as u64, byte_len as u64);
                        let room = if arena.is_some() { len.next_multiple_of(16) } else { len };
                        let seq = next_seq();
                        let merged = merge_if_next(&mut s.queued, seq, |q| q.seq, |prev| {
                            if prev.buffer == buffer
                                && let Some(merged) = can_coalesce_span(
                                    prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len,
                                )
                            {
                                prev.room = prev.len + room;
                                prev.len = merged;
                                prev.pieces += 1;
                                true
                            } else {
                                false
                            }
                        });
                        if !merged {
                            s.queued.push(Queued { seq, buffer, offset, arena, data: data as usize, at, len, pieces: 1, room });
                        }
                        pending[n] = Some(Pending { src: a, dst: data, len: byte_len, writer: &writing[generation] });
                        n += 1;
                        i += 1;
                        s.counts[2 * event as usize] += 1;
                        s.counts[2 * event as usize + 1] += byte_len as u64;
                    }
                    Err(w) => {
                        want = Some(w);
                        break;
                    }
                }
            }
            if !QUEUED.load(Ordering::Relaxed) {
                QUEUED.store(true, Ordering::Release);
            }
        }
        for p in pending.iter_mut().take(n) {
            if let Some(p) = p.take() {
                p.take();
            }
        }
        drop(made.take());
        if let Some(w) = want {
            match w.make() {
                Some(m) => made = Some(m),
                None => {
                    no_upload_memory();
                    return true;
                }
            }
        }
    }
    true
}

/// Every shard's large-write queue and small-write scratch, taken for submission
/// `number` with all shards held briefly and released immediately; large writes
/// are merged into `feed_queued` in [`SEQ`] order, while small writes are moved
/// into `sc` to be coalesced completely outside the shard locks.
/// Returns `(generation, small_min_at, small_max_end)`.
fn take_all(number: u64, feed_queued: &mut Vec<Queued>, sc: &mut SubmitCoalescer) -> (usize, u64, u64) {
    let shards = shards();
    if sc.scratch_pool.len() < shards.len() {
        sc.scratch_pool.resize_with(shards.len(), Vec::new);
    }
    sc.writes.clear();
    let mut small_min = u64::MAX;
    let mut small_max = 0u64;
    let mut sources = usize::from(!feed_queued.is_empty());
    let generation = {
        let mut held: [Option<std::sync::MutexGuard<'static, Shard>>; MAX_SHARDS] =
            [const { None }; MAX_SHARDS];
        for (slot, shard) in held.iter_mut().zip(shards.iter()) {
            *slot = Some(shard.lock().unwrap_or_else(|e| e.into_inner()));
        }
        let generation = next_generation();
        let extra: usize = held[..shards.len()]
            .iter()
            .flatten()
            .map(|s| s.queued.len())
            .sum();
        if extra != 0 {
            feed_queued.reserve(extra);
        }
        for (idx, slot) in held[..shards.len()].iter_mut().enumerate() {
            let Some(guard) = slot.as_mut() else {
                continue;
            };
            let Shard {
                staging,
                queued,
                pending_small,
                scratch,
                pending_min_at,
                pending_max_end,
                ..
            } = &mut **guard;
            if !queued.is_empty() {
                take_queued_pieces(queued, |x| (x.arena, x.pieces), |arena| staging.taken(arena, number));
                feed_queued.extend(queued.drain(..));
                if queued.capacity() > 4096 {
                    queued.shrink_to(4096);
                }
                sources += 1;
            }
            if !pending_small.is_empty() {
                std::mem::swap(scratch, &mut sc.scratch_pool[idx]);
                scratch.clear();
                sc.writes.extend(pending_small.drain(..));
                small_min = small_min.min(*pending_min_at);
                small_max = small_max.max(*pending_max_end);
                *pending_min_at = u64::MAX;
                *pending_max_end = 0;
            }
        }
        generation
    };
    if sources > 1 {
        feed_queued.sort_unstable_by_key(|q| q.seq);
    }
    (generation, small_min, small_max)
}

/// The feed's queue (`into`) with the shards' queues merged in, in [`SEQ`] order.
#[cfg_attr(not(test), allow(dead_code))]
fn merge_in_seq<T>(into: &mut Vec<T>, queues: impl IntoIterator<Item = Vec<T>>, seq: impl Fn(&T) -> u64) {
    let mut sources = usize::from(!into.is_empty());
    for q in queues {
        if !q.is_empty() {
            sources += 1;
            into.extend(q);
        }
    }
    if sources > 1 {
        into.sort_unstable_by_key(|x| seq(x));
    }
}

/// A range queued under a shard's lock whose bytes are copied with the lock released.
struct Pending {
    src: usize,
    dst: *mut u8,
    len: usize,
    writer: &'static AtomicUsize,
}

impl Pending {
    fn take(self) {
        take(self.src, self.dst, self.len);
        WRITER_WAITERS.finish(self.writer, crate::fence::wake_address);
    }
}

/// Whether announcements use the 8-shard unlocked-copy path: `LARP_OPT_FEED_UNLOCKED`,
/// on by default; set `=0` to fall back to the single-lock feed coalescer.
fn outside_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_OPT_FEED_UNLOCKED")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("the fed graphics heap: bytes taken under the feed's lock (LARP_OPT_FEED_UNLOCKED=0), no shards");
        }
        on
    })
}

/// The queue's generation: moved on by each submission that takes the queue.
static GENERATION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Writers still taking bytes, by the parity of their generation.
static WRITING: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

fn next_generation() -> usize {
    GENERATION.fetch_add(1, Ordering::Relaxed) & 1
}

/// Only submissions past the spin and yield phases register here.
struct WriterWaiters(AtomicUsize);

static WRITER_WAITERS: WriterWaiters = WriterWaiters(AtomicUsize::new(0));

impl WriterWaiters {
    fn finish(&self, writing: &AtomicUsize, wake: impl FnOnce(*const std::ffi::c_void)) {
        // Pair with the registration and recheck below. Either the final writer
        // sees a waiter, or the waiter sees the completed copy before sleeping.
        if writing.fetch_sub(1, Ordering::SeqCst) == 1 && self.0.load(Ordering::SeqCst) != 0 {
            wake(writing.as_ptr().cast());
        }
    }

    fn wait(&self, writing: &AtomicUsize) {
        self.0.fetch_add(1, Ordering::SeqCst);
        loop {
            let count = writing.load(Ordering::SeqCst);
            if count == 0 {
                break;
            }
            // SAFETY: Both values are live, aligned and the same width for this
            // call. Keep the old 1 ms backoff if address waits are unavailable.
            unsafe {
                crate::fence::wait_on_address(
                    writing.as_ptr().cast(),
                    std::ptr::from_ref(&count).cast(),
                    size_of::<usize>(),
                    1,
                );
            }
        }
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// With the locks released: waits until every writer of `generation` has
/// finished copying its bytes into upload memory.
fn writers_done(generation: usize) {
    let active_shards = &SHARD_WRITING[..SHARDS_MADE.min(MAX_SHARDS)];
    let mut spins = 0u32;
    let busy = || {
        WRITING[generation].load(Ordering::Acquire) != 0
            || active_shards.iter().any(|w| w.0[generation].load(Ordering::Acquire) != 0)
    };
    let mut since = None;
    while busy() {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else if spins < 320 {
            since.get_or_insert_with(std::time::Instant::now);
            std::thread::yield_now();
        } else {
            // Block so a lower-priority writer can finish (#266). Recheck
            // all active shards once the selected counter drains.
            if let Some(writing) = std::iter::once(&WRITING[generation])
                .chain(active_shards.iter().map(|w| &w.0[generation]))
                .find(|w| w.load(Ordering::Acquire) != 0)
            {
                WRITER_WAITERS.wait(writing);
            }
        }
    }
    if let Some(since) = since {
        let elapsed = since.elapsed();
        crate::host::note_hitch_us(crate::host::HITCH_HEAPFEED, elapsed.as_micros() as u64);
        waited_long(elapsed);
    }
}

const LONG_WAIT: std::time::Duration = std::time::Duration::from_millis(2);

fn waited_long(waited: std::time::Duration) {
    if waited < LONG_WAIT {
        return;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            waited_ms = waited.as_secs_f64() * 1e3,
            "the fed graphics heap: a submission waited for title threads still copying (said once; \
             LARP_OPT_FEED_UNLOCKED=0 takes the bytes under the lock instead, with no wait)"
        );
    });
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// First fill adapted from ka1qux/clancy-larp 25f21397. The caller owns
/// the only reference until publication. Snapshot without holding FEED,
/// then validate under FEED before publishing. A concurrent announcement
/// either invalidates this snapshot or sees the published heap.
fn mapped_fill(shadow: &mut Arc<Shadow>, start: usize, len: usize) -> Option<u64> {
    let dst = Arc::get_mut(shadow)?.fed_mapping()?;
    #[cfg(feature = "diagnostics")]
    if check_on() {
        return None; // The queued fill also initializes the diagnostic model.
    }
    let version = {
        let feed = feed();
        if feed.heap.is_some() || direct::post_cut() {
            return None;
        }
        feed.before_fill
    };
    take(start, dst, len);
    // No submission can reference this private buffer. Drain the WC
    // stores once before publishing it, without entering a shared epoch.
    std::sync::atomic::fence(Ordering::SeqCst);
    Some(version)
}

/// Under FEED, just before publication. Only an unchanged private
/// snapshot can skip staging. A failed fallback must retry before the
/// heap or its stripe marks become visible.
fn first_fill<E>(
    snapshot: Option<u64>,
    announcements: u64,
    post_cut: bool,
    queue: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    if snapshot == Some(announcements) && !post_cut {
        return Ok(true);
    }
    queue()?;
    Ok(false)
}

/// Without a current mapped snapshot, queue the whole range under the
/// feed's lock. Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &mut Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let version = mapped_fill(shadow, start, end - start);
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        let filled = match first_fill(version, feed.before_fill, direct::post_cut(), || {
            feed.queue(start, start, end, &mut made)
        }) {
            Ok(filled) => filled,
            Err(want) => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                drop(made.take());
                let Some(m) = want.make() else {
                    no_upload_memory();
                    return false;
                };
                made = Some(m);
                continue;
            }
        };
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // A staged fill starts with every stripe pending. A mapped fill
        // has no copy in flight (submission 0) and a real first-use mark.
        if let Some(mapped) = shadow.fed_mapping() {
            feed.direct = mapped as usize;
            direct::start(end - start);
            if filled {
                direct::sent(std::iter::once((0, len)), 0);
                direct::wrote(0, end - start);
            }
            tracing::info!(
                mapped_fill = filled,
                "the fed graphics heap in card memory the CPU maps (LARP_HEAP_DIRECT=1)"
            );
        }
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements; nothing compared, nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// Frame heaps 4 and 5 are GPU-written. Until the first flip publishes their
/// ranges, a nonempty read must use the card's copy of the fed heap.
pub(crate) fn touches_cards_own(at: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    if !CARDS_OWN_ANY.load(Ordering::Acquire) {
        return true;
    }
    cards_own_mine(|own| touches_card_ranges(at, len, own.unwrap_or_default()))
}

fn touches_card_ranges(at: u64, len: u64, ranges: &[(usize, usize)]) -> bool {
    let (Ok(from), Ok(len)) = (usize::try_from(at), usize::try_from(len)) else {
        return true;
    };
    let Some(to) = from.checked_add(len) else {
        return true;
    };
    ranges.is_empty() || ranges.iter().any(|&(a, b)| a < to && b > from)
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
struct OutsidePieces {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_len: usize,
    spilled: Vec<(usize, usize)>,
}

impl OutsidePieces {
    #[inline]
    fn new() -> Self {
        Self { inline: [(0, 0); OUTSIDE_INLINE], inline_len: 0, spilled: Vec::new() }
    }

    #[inline]
    fn push(&mut self, piece: (usize, usize)) {
        if self.inline_len < OUTSIDE_INLINE {
            self.inline[self.inline_len] = piece;
            self.inline_len += 1;
        } else {
            self.spilled.push(piece);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    fn iter(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.inline[..self.inline_len].iter().chain(self.spilled.iter())
    }
}

struct OutsideIntoIter {
    inline: [(usize, usize); OUTSIDE_INLINE],
    inline_idx: usize,
    inline_len: usize,
    spilled: std::vec::IntoIter<(usize, usize)>,
}

impl Iterator for OutsideIntoIter {
    type Item = (usize, usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.inline_idx < self.inline_len {
            let item = self.inline[self.inline_idx];
            self.inline_idx += 1;
            Some(item)
        } else {
            self.spilled.next()
        }
    }
}

impl IntoIterator for OutsidePieces {
    type Item = (usize, usize);
    type IntoIter = OutsideIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        OutsideIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spilled: self.spilled.into_iter(),
        }
    }
}

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let (start, stop) = published_range(&RANGE);
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    // `LARP_HEAP_DIRECT`: the feed's lock orders every mark (never the shard path).
    if stop != 0 && !direct::in_use() && written_sharded(address, end, start, stop, event) {
        return;
    }
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    // `LARP_HEAP_DIRECT`: ranges taken for writing in place, written once the lock is let go.
    let mut in_place: Vec<(usize, *mut u8, usize)> = Vec::new();
    loop {
        let mut feed = feed();
        let held = std::time::Instant::now();
        let Some(heap) = &feed.heap else {
            feed.before_fill = feed.before_fill.wrapping_add(1);
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap.end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                let direct = match feed.put_direct(start, a, b, &mut made, &mut in_place) {
                    Ok(direct) => direct,
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                };
                if !direct {
                    match feed.queue(start, a, b, &mut made) {
                        Ok(()) => {}
                        Err(want) => {
                            wanted = Some((want, a));
                            break;
                        }
                    }
                }
                {
                    kept += b - a;
                    count(2 * event as usize, 1);
                    count(2 * event as usize + 1, (b - a) as u64);
                    // With the check: the differing runs this covers are stated.
                    #[cfg(feature = "diagnostics")]
                    if let Feed { follow, model: Some(model), .. } = &mut *feed {
                        follow.stated(a, b, event, model, start);
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        // `LARP_HEAP_DIRECT`: the memcpy order taken while the feed's lock
        // is still held (P1: concurrent announcements' bytes land in
        // decision order, never interleaved), the epoch entered under it
        // too so the cut waits for these bytes.
        let direct = if in_place.is_empty() {
            None
        } else {
            Some((direct::write_order(), direct::writing(in_place.len())))
        };
        drop(feed);
        count(HELD_US, held.elapsed().as_micros() as u64);
        // `LARP_HEAP_DIRECT`: the bytes taken in place, with no feed lock
        // held but serialized against each other in announcement order.
        if let Some((order, direct_epoch)) = direct {
            for &(from, dst, len) in &in_place {
                take(from, dst, len);
            }
            direct::written(direct_epoch, in_place.len());
            drop(order);
            in_place.clear();
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                no_upload_memory();
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = published_range(&RANGE);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    {
        // Told at every frame flip, mostly unchanged: avoid taking the write
        // lock and `FEED` mutex when the canonicalized ranges match.
        let shared = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
        if shared.as_deref() == Some(&joined) {
            return;
        }
    }
    {
        let mut shared = CARDS_OWN.write().unwrap_or_else(|e| e.into_inner());
        if shared.as_deref() == Some(&joined) {
            return;
        }
        *shared = Some(Arc::new(joined.clone()));
        CARDS_OWN_GEN.fetch_add(1, Ordering::Release);
    }
    CARDS_OWN_ANY.store(!joined.is_empty(), Ordering::Release);
    feed().cards_own = joined;
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): with the check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
static FLIPS: AtomicU64 = AtomicU64::new(0);

/// A program whose bind asked for a range: its stage and the first 8 bytes
/// of its hash, as other lines print programs.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Program {
    stage: &'static str,
    hash: u64,
}

#[cfg(feature = "diagnostics")]
fn program_words(program: Option<Program>) -> String {
    match program {
        Some(p) => format!("{} {:016x}", p.stage, p.hash),
        None => "no program (a bind outside a stage's roots and tables)".to_owned(),
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// With the check: the program whose stage this thread binds
    /// ([`Binding`]).
    static PROGRAM: std::cell::Cell<Option<Program>> = const { std::cell::Cell::new(None) };
    /// With the check: the submission this thread prepares: its host
    /// queue ([`Submitting`], `usize::MAX` none), and whether its lists are
    /// a part a queue held behind a wait and released ([`Released`]).
    static SUBMITTING: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((usize::MAX, false)) };
}

/// With the check, while a stage of a draw or dispatch is bound
/// (`crate::draw`, `State::bind`): the asks of the fed heap this thread
/// makes meanwhile are that stage's program's. Nothing without the check.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Binding(Option<Option<Program>>);

#[cfg(feature = "diagnostics")]
impl Binding {
    /// The stage `stage` of the program whose hash is `hash` (as logged).
    pub(crate) fn stage(stage: &'static str, hash: &str) -> Binding {
        if !check_on() {
            return Binding(None);
        }
        let hash = hash.get(..16).and_then(|h| u64::from_str_radix(h, 16).ok()).unwrap_or(0);
        Binding(Some(PROGRAM.replace(Some(Program { stage, hash }))))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Binding {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PROGRAM.set(before);
        }
    }
}

/// With the check, while `Host::submit` prepares a submission on this
/// thread: the host queue its lists go to (`crate::queues`).
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Submitting(Option<usize>);

#[cfg(feature = "diagnostics")]
impl Submitting {
    pub(crate) fn to(queue: usize) -> Submitting {
        if !check_on() {
            return Submitting(None);
        }
        let (before, held) = SUBMITTING.get();
        SUBMITTING.set((queue, held));
        Submitting(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Submitting {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((before, SUBMITTING.get().1));
        }
    }
}

/// With the check, while a part a queue held behind a wait is submitted
/// (`crate::queue::release_held`): its lists are such a part.
#[cfg(feature = "diagnostics")]
#[must_use]
pub(crate) struct Released(Option<bool>);

#[cfg(feature = "diagnostics")]
impl Released {
    pub(crate) fn part() -> Released {
        if !check_on() {
            return Released(None);
        }
        let (queue, before) = SUBMITTING.get();
        SUBMITTING.set((queue, true));
        Released(Some(before))
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Released {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            SUBMITTING.set((SUBMITTING.get().0, before));
        }
    }
}

/// Who asked for a range: the bind's kind (`crate::askwhy`), and the
/// program whose bind it was.
#[cfg(feature = "diagnostics")]
type Asker = (&'static str, Option<Program>);

/// With the check: the ranges of the fed heap a list's binds read (each
/// ask of the fed heap's copy, `Shadow::refresh`), each once, compared with
/// the model at the list's submission ([`Reads::check`]). Left out: asks
/// that declare no size, asks of what the card writes (unordered views, a
/// copy's destination), asks spanning a whole copy, and asks of more than
/// [`reads::WIDEST`] bytes (a view of a pool, a frame heap or the heap
/// itself that its stage reads a part of by an index: most of it is other
/// lists' memory, some still being written), each counted. A range asked
/// for twice in a list is its first asker's.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Reads {
    /// The first address, the bytes, and who asked.
    ranges: Vec<(u64, u64, Asker)>,
    seen: std::collections::HashSet<(u64, u64)>,
    /// [`FLIPS`] when the first range was noted: the frame the list's
    /// binds were recorded in.
    recorded: u64,
}

/// The reads' counts since the last report: ranges compared and their
/// bytes; ranges that differed, their differing bytes, and of the ranges
/// those in the transient pool; asks left out for no size, for their kind;
/// ranges cut for the card's own memory; ranges that could not be read;
/// asks left out for their width.
#[cfg(feature = "diagnostics")]
static READS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
#[cfg(feature = "diagnostics")]
mod reads {
    pub(super) const RANGES: usize = 0;
    pub(super) const BYTES: usize = 1;
    pub(super) const DIFFER: usize = 2;
    pub(super) const DIFFER_BYTES: usize = 3;
    pub(super) const DIFFER_TRANSIENT: usize = 4;
    pub(super) const NO_SIZE: usize = 5;
    pub(super) const KIND: usize = 6;
    pub(super) const OWN: usize = 7;
    pub(super) const UNREAD: usize = 8;
    pub(super) const WIDE: usize = 9;
    /// The bytes of the widest ask compared.
    pub(super) const WIDEST: u64 = 1 << 20;
    /// The differing ranges said in full between two reports, at most:
    /// this many for each part of the heap, none of them said before (the
    /// ranges of a run's start do not use up the world's).
    pub(super) const SAID_MOST: u32 = 8;
    /// And in a whole run, at most: each differing range is looked for
    /// among those said.
    pub(super) const SAID_IN_ALL: usize = 1024;
    /// The readers the report names, the most differing ranges first.
    pub(super) const READERS_SAID: usize = 16;
}

/// The list being submitted, for the check ([`Reads::check`]): its host
/// queue (`usize::MAX`: not known), whether it is a part a queue held and
/// released, its submission's number (`crate::host::started`), and
/// [`FLIPS`] when its binds were recorded.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Sent {
    queue: usize,
    held: bool,
    number: u64,
    recorded: u64,
}

/// A reader of a differing range in the tally: who asked, the heap's part,
/// the host queue, whether the list was a released part, and whether it was
/// submitted after a flip that followed the recording of its binds.
#[cfg(feature = "diagnostics")]
type ReaderKey = (Asker, &'static str, usize, bool, bool);

/// The differing ranges and their differing bytes since the last report, by
/// reader.
#[cfg(feature = "diagnostics")]
static READS_BY: Mutex<Vec<(ReaderKey, (u64, u64))>> = Mutex::new(Vec::new());

/// The differing ranges said in full so far (their first address and
/// bytes), and how many of each part of the heap since the last report
/// ([`reads::SAID_MOST`]).
#[cfg(feature = "diagnostics")]
type Said = (Vec<(usize, usize)>, Vec<(&'static str, u32)>);
#[cfg(feature = "diagnostics")]
static READS_SAID: Mutex<Said> = Mutex::new((Vec::new(), Vec::new()));

/// Whether the differing range `[a, b)` in `part` is to be said in full:
/// not said before, and its part's count not full.
#[cfg(feature = "diagnostics")]
fn say(a: usize, b: usize, part: &'static str) -> bool {
    let mut said = READS_SAID.lock().unwrap_or_else(|e| e.into_inner());
    let (ranges, parts) = &mut *said;
    if ranges.len() >= reads::SAID_IN_ALL || ranges.contains(&(a, b - a)) {
        return false;
    }
    let at = match parts.iter().position(|(p, _)| *p == part) {
        Some(at) => at,
        None => {
            parts.push((part, 0));
            parts.len() - 1
        }
    };
    if parts[at].1 >= reads::SAID_MOST {
        return false;
    }
    parts[at].1 += 1;
    ranges.push((a, b - a));
    true
}

#[cfg(feature = "diagnostics")]
impl Reads {
    /// A bind asks for `len` bytes at title address `address` of the fed
    /// heap (cut to the heap's end), by `ask`, for the program this thread
    /// binds ([`Binding`]).
    pub(crate) fn note(&mut self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        use crate::askwhy::Who;
        if matches!(ask.who(), Who::RootUav | Who::TableUav | Who::CopyDest | Who::HeapViews | Who::RtWhole) {
            READS[reads::KIND].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(declared) = ask.declared() else {
            READS[reads::NO_SIZE].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let len = len.min(declared);
        if len > reads::WIDEST {
            READS[reads::WIDE].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if len != 0 && self.seen.insert((address, len)) {
            if self.ranges.is_empty() {
                self.recorded = FLIPS.load(Ordering::Relaxed);
            }
            self.ranges.push((address, len, (ask.who_words(), PROGRAM.get())));
        }
    }

    /// At the list's submission, before the copies queued are sent: each
    /// range's bytes in title memory against the model, the submission
    /// as this thread prepares it ([`Submitting`], [`Released`]).
    pub(crate) fn check(&mut self) {
        if !self.ranges.is_empty() {
            let (queue, held) = SUBMITTING.get();
            compare(&self.ranges, Sent { queue, held, number: crate::host::started(), recorded: self.recorded });
        }
        self.ranges.clear();
        self.seen.clear();
    }

    /// At the list's reset.
    pub(crate) fn reuse(&mut self) {
        use crate::host::Reuse;
        self.ranges.reuse();
        self.seen.reuse();
    }
}

/// Differing bytes less than this far apart are one run.
#[cfg(feature = "diagnostics")]
const RUN_GAP: usize = 16;
/// The runs of a differing range said and followed, at most: its first.
#[cfg(feature = "diagnostics")]
const RUNS: usize = 8;
/// The bytes of title memory kept from a run's start at the submission,
/// against which an announcement's are held ([`Stated::same`]).
#[cfg(feature = "diagnostics")]
const SAMPLE: usize = 16;
/// The flips after a submission over which its differing ranges are
/// followed: as many as a frame heap has buffers at most, so a range of a
/// frame heap is not followed into its buffer's next frame.
#[cfg(feature = "diagnostics")]
const FOLLOW_FLIPS: u64 = 3;
/// The differing ranges followed at once, at most; more are counted.
#[cfg(feature = "diagnostics")]
const FOLLOW_MOST: usize = 4096;

/// An announcement ([`written`]) that covered the first byte of a run of
/// differing bytes after the list's submission.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
struct Stated {
    event: Event,
    /// Whether the list's flight had landed (`crate::host::finished`).
    landed: bool,
    /// Flips between the submission and the announcement.
    flips: u64,
    /// Whether the announcement carried, from the run's start, the bytes
    /// title memory held at the submission: the bytes the list was sent
    /// beside are the ones the title stated final then.
    same: bool,
}

/// A run of differing bytes of a followed range: title memory `[from, to)`,
/// the first [`SAMPLE`] bytes from `from` at the submission (`n` of them),
/// and the first announcement that covered `from`.
#[cfg(feature = "diagnostics")]
struct Run {
    from: usize,
    to: usize,
    now: [u8; SAMPLE],
    n: u8,
    stated: Option<Stated>,
}

/// A differing range of a list's reads, followed from the list's
/// submission until each of its runs is stated or [`FOLLOW_FLIPS`] flips
/// have passed.
#[cfg(feature = "diagnostics")]
struct Followed {
    /// Its number in the lines.
    id: u64,
    /// Whether the range was said in full: its outcome is said too.
    said: bool,
    /// Title memory `[at, at + len)`, in the heap's part `part`.
    at: usize,
    len: usize,
    part: &'static str,
    asker: Asker,
    sent: Sent,
    /// [`FLIPS`] at the submission.
    flip: u64,
    runs: Vec<Run>,
    /// The range's runs beyond those followed.
    more: u32,
}

#[cfg(feature = "diagnostics")]
impl Followed {
    /// The line said when a range said in full is settled.
    fn line(&self) -> String {
        let stated = self.runs.iter().filter(|r| r.stated.is_some()).count();
        let runs: Vec<String> = self
            .runs
            .iter()
            .map(|r| {
                let place = format!("+{:#x} ({} bytes)", r.from - self.at, r.to - r.from);
                match r.stated {
                    None => format!("{place}: not stated"),
                    Some(s) => format!(
                        "{place}: {} {} {} flips after the submission, {} bytes",
                        s.event.words(),
                        if s.landed { "after its flight landed," } else { "before its flight landed," },
                        s.flips,
                        if s.same { "the same" } else { "other" },
                    ),
                }
            })
            .collect();
        format!(
            "the fed graphics heap's range {} ({:#x} bytes at {:#x} in {}, read by a {} of {}, submission {}) followed to the \
             title's statements: {stated} of its first {} runs of differing bytes (of {}) stated by the flip {FOLLOW_FLIPS} \
             after the submission: {}",
            self.id,
            self.len,
            self.at,
            self.part,
            self.asker.0,
            program_words(self.asker.1),
            self.sent.number,
            self.runs.len(),
            self.runs.len() + self.more as usize,
            runs.join(", "),
        )
    }
}

/// The outcome of a settled range, by its first run: stated before the
/// list's flight landed (the same bytes, other bytes), after it landed and
/// before the next flip (same, other), by flip [`FOLLOW_FLIPS`] (same,
/// other), or not by then.
#[cfg(feature = "diagnostics")]
const OUTCOMES: usize = 7;

#[cfg(feature = "diagnostics")]
fn outcome(stated: Option<Stated>) -> usize {
    match stated {
        Some(s) if !s.landed => usize::from(!s.same),
        Some(s) if s.flips == 0 => 2 + usize::from(!s.same),
        Some(s) => 4 + usize::from(!s.same),
        None => 6,
    }
}

/// The ranges settled since the last report, by the heap's part, whether
/// the list was submitted after a flip that followed its recording, and
/// whether it was a released part ([`outcome`]); and the differing ranges
/// not followed ([`FOLLOW_MOST`]).
#[cfg(feature = "diagnostics")]
type OutcomeKey = (&'static str, bool, bool);
#[cfg(feature = "diagnostics")]
static SETTLED: Mutex<Vec<(OutcomeKey, [u64; OUTCOMES])>> = Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
static UNFOLLOWED: AtomicU64 = AtomicU64::new(0);

/// The differing ranges being followed, under the feed's lock: a range is
/// added at its list's submission ([`compare`]), every announcement queued
/// marks the runs whose first byte it covers ([`Follow::stated`]), and at
/// each flip the ranges whose runs are all stated, or whose
/// [`FOLLOW_FLIPS`] flips have passed, are settled ([`Follow::flipped`]).
#[cfg(feature = "diagnostics")]
struct Follow {
    ranges: Vec<Followed>,
    /// Each followed run's first byte, its range's place in `ranges` and
    /// its place in that range's runs; sorted by the first byte when
    /// `sorted`.
    index: Vec<(usize, u32, u8)>,
    sorted: bool,
    next: u64,
}

#[cfg(feature = "diagnostics")]
impl Follow {
    const fn new() -> Follow {
        Follow { ranges: Vec::new(), index: Vec::new(), sorted: true, next: 0 }
    }

    /// A differing range `[at, at + now.len())` of a list's reads at its
    /// submission: `runs` its first runs of differing bytes (offsets from
    /// `at`), `more` the others, `now` title memory over it. Its number,
    /// unless [`FOLLOW_MOST`] are followed already.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        at: usize,
        now: &[u8],
        part: &'static str,
        asker: Asker,
        sent: Sent,
        runs: &[(usize, usize)],
        more: u32,
        said: bool,
    ) -> Option<u64> {
        if self.ranges.len() >= FOLLOW_MOST {
            UNFOLLOWED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let id = self.next;
        self.next += 1;
        let place = self.ranges.len() as u32;
        let index = &mut self.index;
        let runs = runs
            .iter()
            .enumerate()
            .map(|(k, &(from, to))| {
                let n = SAMPLE.min(now.len() - from);
                let mut sample = [0; SAMPLE];
                sample[..n].copy_from_slice(&now[from..from + n]);
                index.push((at + from, place, k as u8));
                Run { from: at + from, to: at + to, now: sample, n: n as u8, stated: None }
            })
            .collect();
        self.sorted = false;
        self.ranges.push(Followed {
            id,
            said,
            at,
            len: now.len(),
            part,
            asker,
            sent,
            flip: FLIPS.load(Ordering::Relaxed),
            runs,
            more,
        });
        Some(id)
    }

    /// An announcement `event` of `[from, to)` was queued, its bytes now in
    /// `model` (the heap's from `start`): each followed run whose first
    /// byte it covers and that nothing stated yet is stated by it.
    fn stated(&mut self, from: usize, to: usize, event: Event, model: &[u8], start: usize) {
        if self.index.is_empty() {
            return;
        }
        if !self.sorted {
            self.index.sort_unstable_by_key(|r| r.0);
            self.sorted = true;
        }
        let Follow { ranges, index, .. } = self;
        let (flips, finished) = (FLIPS.load(Ordering::Relaxed), crate::host::finished());
        let first = index.partition_point(|r| r.0 < from);
        for &(at, place, k) in index[first..].iter().take_while(|r| r.0 < to) {
            let range = &mut ranges[place as usize];
            let run = &mut range.runs[usize::from(k)];
            if run.stated.is_some() {
                continue;
            }
            let n = usize::from(run.n).min(to - at);
            run.stated = Some(Stated {
                event,
                landed: finished >= range.sent.number,
                flips: flips.saturating_sub(range.flip),
                same: model[at - start..at - start + n] == run.now[..n],
            });
        }
    }

    /// Flip `now` ([`FLIPS`]): the ranges whose runs are all stated, or
    /// whose [`FOLLOW_FLIPS`] flips have passed, are settled and counted;
    /// the lines of those said in full come back.
    fn flipped(&mut self, now: u64) -> Vec<String> {
        let mut lines = Vec::new();
        let before = self.ranges.len();
        let mut settled = SETTLED.lock().unwrap_or_else(|e| e.into_inner());
        self.ranges.retain(|r| {
            if now < r.flip + FOLLOW_FLIPS && r.runs.iter().any(|run| run.stated.is_none()) {
                return true;
            }
            let key = (r.part, r.flip > r.sent.recorded, r.sent.held);
            let at = match settled.iter().position(|(k, _)| *k == key) {
                Some(at) => at,
                None => {
                    settled.push((key, [0; OUTCOMES]));
                    settled.len() - 1
                }
            };
            settled[at].1[outcome(r.runs.first().and_then(|run| run.stated))] += 1;
            if r.said {
                lines.push(r.line());
            }
            false
        });
        if self.ranges.len() != before {
            self.index.clear();
            for (place, r) in self.ranges.iter().enumerate() {
                for (k, run) in r.runs.iter().enumerate() {
                    self.index.push((run.from, place as u32, k as u8));
                }
            }
            self.sorted = false;
        }
        lines
    }
}

/// The ranges a list being submitted reads in the fed heap (the first
/// address, the bytes, who asked), outside the card's own: title memory now
/// against the model, under the feed's lock (every announcement so far is
/// in the model, and its copy goes ahead of the submission). A range that
/// differs is counted by its reader ([`ReaderKey`]), followed ([`Follow`]),
/// and the first [`reads::SAID_MOST`] apart ones of each part since the
/// last report are said with
/// the list's submission, the runs of differing bytes, and sixteen bytes of
/// both from the first that differs.
#[cfg(feature = "diagnostics")]
fn compare(ranges: &[(u64, u64, Asker)], sent: Sent) {
    let add = |at: usize, n: u64| {
        READS[at].fetch_add(n, Ordering::Relaxed);
    };
    let mut feed = feed();
    let Feed { heap, model, follow, cards_own, regions, .. } = &mut *feed;
    let (Some(heap), Some(model)) = (heap.as_ref(), model.as_ref()) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    let late = FLIPS.load(Ordering::Relaxed).saturating_sub(sent.recorded);
    let mut now: Vec<u8> = Vec::new();
    for &(address, len, asker) in ranges {
        let (from, to) = ((address as usize).max(heap.start), (address.saturating_add(len) as usize).min(heap.end));
        if from >= to {
            continue;
        }
        let pieces = outside(from, to, cards_own.as_slice());
        if pieces.iter().map(|&(a, b)| b - a).sum::<usize>() < to - from {
            add(reads::OWN, 1);
        }
        for (a, b) in pieces {
            now.resize(b - a, 0);
            if !crate::safecopy::copy_known(a as *const u8, now.as_mut_ptr(), b - a) && !crate::host::read_title(a as *const u8, &mut now) {
                add(reads::UNREAD, 1);
                continue;
            }
            add(reads::RANGES, 1);
            add(reads::BYTES, (b - a) as u64);
            let went = &model[a - heap.start..b - heap.start];
            if now.as_slice() == went {
                continue;
            }
            // The differing bytes, and their runs (offsets from `a`): the
            // first [`RUNS`] kept, the others counted.
            let mut runs: Vec<(usize, usize)> = Vec::new();
            let (mut differing, mut more, mut end, mut kept) = (0u64, 0u32, None::<usize>, false);
            for (i, _) in now.iter().zip(went).enumerate().filter(|(_, (x, y))| x != y) {
                differing += 1;
                if end.is_some_and(|e| i < e + RUN_GAP) {
                    if kept && let Some(run) = runs.last_mut() {
                        run.1 = i + 1;
                    }
                } else {
                    kept = runs.len() < RUNS;
                    if kept {
                        runs.push((i, i + 1));
                    } else {
                        more += 1;
                    }
                }
                end = Some(i + 1);
            }
            let first = runs.first().map_or(0, |r| r.0);
            let in_transient = (transient.0..transient.1).contains(&a);
            let part = if in_transient {
                "the transient pool"
            } else {
                regions.iter().find(|r| (r.from..r.to).contains(&a)).map_or("elsewhere in the heap", |r| r.name)
            };
            add(reads::DIFFER, 1);
            add(reads::DIFFER_BYTES, differing);
            add(reads::DIFFER_TRANSIENT, u64::from(in_transient));
            {
                let key = (asker, part, sent.queue, sent.held, late > 0);
                let mut by = READS_BY.lock().unwrap_or_else(|e| e.into_inner());
                match by.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, n)) => {
                        n.0 += 1;
                        n.1 += differing;
                    }
                    None => by.push((key, (1, differing))),
                }
            }
            let said = say(a, b, part);
            let id = follow.add(a, &now, part, asker, sent, &runs, more, said);
            if said {
                let hex = |bytes: &[u8]| bytes[first..bytes.len().min(first + 16)].iter().map(|b| format!("{b:02x}")).collect::<String>();
                let places: Vec<String> = runs.iter().map(|&(x, y)| format!("+{x:#x} ({} bytes)", y - x)).collect();
                tracing::warn!(
                    "the fed graphics heap at a list's submission (frame {}, submission {} to the {} queue{}, {late} flips after \
                     its binds were recorded): the {:#x} bytes at {a:#x} in {part} that a {} of {} reads differ from what \
                     went up in {differing} bytes, in {} runs (bytes under {RUN_GAP} apart are one run), the first {}; at \
                     +{first:#x}: went up {}, there now {}; the ask was {len:#x} bytes at {address:#x}; {}",
                    crate::frame::current(),
                    sent.number,
                    queue_words(sent.queue),
                    if sent.held { ", a part held behind a wait and released" } else { "" },
                    b - a,
                    asker.0,
                    program_words(asker.1),
                    runs.len() + more as usize,
                    places.join(", "),
                    hex(went),
                    hex(&now),
                    match id {
                        Some(id) => format!("followed as range {id}"),
                        None => format!("not followed ({FOLLOW_MOST} are)"),
                    },
                );
            }
        }
    }
}

/// A host queue's name for the check's lines.
#[cfg(feature = "diagnostics")]
fn queue_words(queue: usize) -> &'static str {
    if queue == usize::MAX { "unknown" } else { crate::queues::name(queue) }
}

/// The diagnostics report's lines of the check ([`CHECKED`], [`READS`],
/// [`SETTLED`]), per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    if !check_on() {
        return;
    }
    let [flips, bytes, pages, own] = CHECKED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::debug!(
        "the fed graphics heap's check per frame: {flips:.2} flips checked, {bytes:.0} bytes of title memory differing \
         from what went up, in {pages:.1} pages of 4 KiB, {own:.0} of the bytes in the card's own ranges"
    );
    let r = READS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by = std::mem::take(&mut *READS_BY.lock().unwrap_or_else(|e| e.into_inner()));
    by.sort_unstable_by_key(|&(_, (ranges, _))| std::cmp::Reverse(ranges));
    let (named, rest) = by.split_at(by.len().min(reads::READERS_SAID));
    let mut readers: Vec<String> = named
        .iter()
        .map(|&(((who, program), part, queue, held, late), (ranges, bytes))| {
            format!(
                "a {who} of {} in {part}, {} queue{}{}: {ranges} ({bytes} bytes)",
                program_words(program),
                queue_words(queue),
                if held { ", released parts" } else { "" },
                if late { ", submitted after a flip since their recording" } else { "" },
            )
        })
        .collect();
    if !rest.is_empty() {
        readers.push(format!(
            "{} other readers: {} ({} bytes)",
            rest.len(),
            rest.iter().map(|(_, (n, _))| n).sum::<u64>(),
            rest.iter().map(|(_, (_, b))| b).sum::<u64>()
        ));
    }
    tracing::debug!(
        "the fed graphics heap's reads at lists' submissions per frame: {:.1} ranges ({:.2} MB) of binds compared with \
         what went up, {:.2} differing ({:.1} bytes), {:.2} of them in the transient pool; not compared: {:.1} asks with \
         no size, {:.1} of what the card writes or of a whole copy, {:.1} wider than {} bytes, {:.2} ranges cut for the \
         card's own memory, {:.2} not readable; differing since the last line, by reader (ranges, not per frame): [{}]; \
         said in full since the start {} (at most {} apart ones of each part between two lines)",
        r[reads::RANGES],
        r[reads::BYTES] / 1e6,
        r[reads::DIFFER],
        r[reads::DIFFER_BYTES],
        r[reads::DIFFER_TRANSIENT],
        r[reads::NO_SIZE],
        r[reads::KIND],
        r[reads::WIDE],
        reads::WIDEST,
        r[reads::OWN],
        r[reads::UNREAD],
        readers.join(", "),
        READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).0.len(),
        reads::SAID_MOST,
    );
    READS_SAID.lock().unwrap_or_else(|e| e.into_inner()).1.clear();
    let settled = std::mem::take(&mut *SETTLED.lock().unwrap_or_else(|e| e.into_inner()));
    let settled: Vec<String> = settled
        .iter()
        .map(|&((part, late, held), n)| {
            format!(
                "{part}, lists submitted {}{}: before their flights landed {}/{}, after and before the next flip {}/{}, by \
                 flip {FOLLOW_FLIPS} {}/{}, not stated {}",
                if late { "after a flip since their recording" } else { "in the frame they were recorded in" },
                if held { ", released parts" } else { "" },
                n[0],
                n[1],
                n[2],
                n[3],
                n[4],
                n[5],
                n[6],
            )
        })
        .collect();
    tracing::debug!(
        "the fed graphics heap's differing ranges settled since the last line (ranges, not per frame), by the first \
         announcement after the submission that covered the first byte of their first run of differing bytes, the \
         same/other bytes as title memory held there at the submission: [{}]; {} differing ranges not followed",
        settled.join("; "),
        UNFOLLOWED.swap(0, Ordering::Relaxed),
    );
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let mut c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    for shard in shards() {
        let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
        for (sum, n) in c.iter_mut().zip(std::mem::replace(&mut s.counts, [0; 2 * EVENTS + 6])) {
            *sum += n;
        }
    }
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
    lie_line(frames);
    direct::line(frames);
}

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const LIE_NEAR: u64 = 64;
const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
fn lie(queued: &[Queued]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(q.buffer == r.buffer && q.offset == r.offset + r.len);
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// Sends the queued heap bytes ahead of submission `number`. Staging cuts
/// remain alive until that submission finishes on its own queue.
pub(crate) fn send(number: u64, send: impl FnOnce(&[CopyUp<&ID3D12Resource>])) {
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    thread_local! {
        static SPARE: std::cell::RefCell<Vec<Queued>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut queued = SPARE.take();
    let mut made = None;
    let (mut guard, held) = loop {
        let mut guard = feed();
        let held = std::time::Instant::now();
        let Err(want) = guard.flush_pending(&mut made) else {
            break (guard, held);
        };
        drop(guard);
        count(HELD_US, held.elapsed().as_micros() as u64);
        drop(made.take());
        match want.make() {
            Some(upload) => made = Some(upload),
            None => {
                no_upload_memory();
                // Leave the unflushed writes buffered for the next drain.
                let guard = feed();
                break (guard, std::time::Instant::now());
            }
        }
    };
    let mut sc = SUBMIT_COALESCE.lock().unwrap_or_else(|e| e.into_inner());
    QUEUED.store(!guard.pending_small.is_empty(), Ordering::Release);
    std::mem::swap(&mut queued, &mut guard.queued);
    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
    let (generation, small_min, small_max) = take_all(number, &mut queued, &mut sc);
    direct::sent(queued.iter().map(|q| (q.at, q.len)), number);
    let heap_info = (!queued.is_empty() || !sc.writes.is_empty()).then(|| {
        let heap = guard.heap.as_ref().expect("queued copies have a fed heap");
        (heap.start, heap.shadow.buffer.clone())
    });
    drop(guard);
    count(HELD_US, held.elapsed().as_micros() as u64);
    let Some((heap_start, buffer)) = heap_info else {
        drop(sc);
        drop(made);
        writers_done(generation);
        SPARE.set(queued);
        return;
    };
    if !sc.writes.is_empty() {
        let own_gen = CARDS_OWN_GEN.load(Ordering::Acquire);
        if sc.cards_own_gen != own_gen {
            sc.cards_own = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner()).clone();
            sc.cards_own_gen = own_gen;
        }
        let SubmitCoalescer {
            staging,
            writes,
            overlap_writes,
            scratch_pool,
            blocks,
            block_buf,
            skip_ranges,
            conflict_seqs,
            queued_spans,
            cards_own,
            ..
        } = &mut *sc;
        let cards_own_slice: &[(usize, usize)] = cards_own.as_deref().map_or(&[], Vec::as_slice);
        let max_gap = if cards_own_slice.is_empty() { 0 } else { coalesce_gap() };
        partition_overlapping_small_writes(
            queued.iter().map(|q| (q.at, q.at.saturating_add(q.len), q.seq)),
            writes,
            small_min,
            small_max,
            overlap_writes,
            conflict_seqs,
            queued_spans,
        );
        clear_submit_batch(queued_spans);
        if !writes.is_empty() {
            // Merge `cards_own`, all large `queued` spans, and any `overlap_writes`
            // spans into non-bridgeable barriers so every clean small write gets
            // full `COALESCE_GAP` coalescing in one pass without ever crossing a
            // large or overlapping write.
            let barriers: &[(usize, usize)] = if max_gap == 0 || (queued.is_empty() && overlap_writes.is_empty()) {
                cards_own_slice
            } else {
                build_skip_ranges(cards_own_slice, heap_start, &queued, overlap_writes, skip_ranges);
                skip_ranges.as_slice()
            };
            flush_sharded_batch(
                writes,
                scratch_pool,
                heap_start,
                barriers,
                max_gap,
                number,
                staging,
                blocks,
                block_buf,
                &mut queued,
                &mut made,
            );
        }
        if !overlap_writes.is_empty() {
            // Only the rare small writes that literally overlap a large write
            // are epoch-partitioned around conflicting `q.seq`s with `max_gap = 0`.
            overlap_writes.sort_unstable_by_key(|w| w.seq);
            let mut cursor = 0usize;
            for &boundary in conflict_seqs.iter() {
                let split = cursor + overlap_writes[cursor..].partition_point(|w| w.seq < boundary);
                if split > cursor {
                    flush_sharded_batch(
                        &mut overlap_writes[cursor..split],
                        scratch_pool,
                        heap_start,
                        cards_own_slice,
                        0,
                        number,
                        staging,
                        blocks,
                        block_buf,
                        &mut queued,
                        &mut made,
                    );
                }
                cursor = split;
            }
            if cursor < overlap_writes.len() {
                flush_sharded_batch(
                    &mut overlap_writes[cursor..],
                    scratch_pool,
                    heap_start,
                    cards_own_slice,
                    0,
                    number,
                    staging,
                    blocks,
                    block_buf,
                    &mut queued,
                    &mut made,
                );
            }
            queued.sort_unstable_by_key(|q| q.seq);
        }
        clear_submit_batch(overlap_writes);
        clear_submit_batch(writes);
        for buf in scratch_pool.iter_mut() {
            buf.clear();
            if buf.capacity() > SHARD_SCRATCH_CAP {
                buf.shrink_to(SHARD_SCRATCH_CAP / 2);
            }
        }
        if block_buf.capacity() > MAX_SPAN_BYTES as usize {
            block_buf.clear();
            block_buf.shrink_to(65536);
        }
        clear_submit_batch(blocks);
        clear_submit_batch(skip_ranges);
        clear_submit_batch(conflict_seqs);
    }
    drop(sc);
    drop(made);
    writers_done(generation);
    if queued.is_empty() {
        SPARE.set(queued);
        return;
    }
    if crate::cardzones::times() {
        lie(&queued);
    }
    const STACK_COPIES: usize = 128;
    if queued.len() <= STACK_COPIES {
        const { assert!(!std::mem::needs_drop::<CopyUp<&ID3D12Resource>>()); }
        let mut stack = [const { std::mem::MaybeUninit::<CopyUp<&ID3D12Resource>>::uninit() }; STACK_COPIES];
        for (dst, q) in stack.iter_mut().zip(queued.iter()) {
            dst.write(CopyUp {
                class: CopyClass::Heap,
                to: &buffer,
                from: &q.buffer,
                offset: q.offset,
                at: q.at,
                len: q.len,
            });
        }
        // SAFETY: the first `queued.len()` entries were just initialized, and
        // `CopyUp<&ID3D12Resource>` has no drop glue.
        let copies = unsafe {
            std::slice::from_raw_parts(stack.as_ptr().cast::<CopyUp<&ID3D12Resource>>(), queued.len())
        };
        send(copies);
    } else {
        let copies: Vec<_> = queued
            .iter()
            .map(|q| CopyUp {
                class: CopyClass::Heap,
                to: &buffer,
                from: &q.buffer,
                offset: q.offset,
                at: q.at,
                len: q.len,
            })
            .collect();
        send(&copies);
    }
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued.drain(..) {
        if q.arena.is_none() {
            crate::host::retire(q.buffer);
        }
    }
    SPARE.set(queued);
}

#[cfg(test)]
mod staged_tests {
    use super::staged_offset;

    #[test]
    fn last_staged_upload_absorbs_overwrites_and_adjacent_bytes_without_crossing_gaps() {
        assert_eq!(staged_offset(100, 23, 32, 105, 4), Some(5));
        assert_eq!(staged_offset(100, 23, 32, 118, 14), Some(18));
        assert_eq!(staged_offset(100, 23, 32, 123, 9), Some(23));
        assert_eq!(staged_offset(100, 23, 32, 124, 1), None);
        assert_eq!(staged_offset(100, 23, 32, 123, 10), None);
        assert_eq!(staged_offset(100, 23, 32, 99, 8), None);
        assert_eq!(staged_offset(100, 23, 23, 123, 1), None);
        assert_eq!(staged_offset(100, 23, 23, 120, 3), Some(20));
    }
}

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    #[test]
    fn coalesces_overlapping_touching_and_nearby_outside_cards_own() {
        let heap_start = 0x1000_0000usize;
        let cards_own = vec![(heap_start + 500, heap_start + 600)];
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 64 },
            // Overlaps first write (later scratch_off wins)
            SmallWrite { at: 32, scratch_off: 64, len: 64 },
            // Gap of 128 bytes (<= 512, outside cards_own) -> merges
            SmallWrite { at: 224, scratch_off: 128, len: 64 },
            // Gap crosses cards_own [500, 600) -> MUST NOT merge
            SmallWrite { at: 620, scratch_off: 192, len: 32 },
            // Touching [620, 652) -> merges
            SmallWrite { at: 652, scratch_off: 224, len: 32 },
            // Gap > 512 -> separate block
            SmallWrite { at: 2000, scratch_off: 256, len: 16 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 512, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 288, true));
        assert_eq!(
            writes[blocks[0].first..blocks[0].first + blocks[0].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![0, 64, 128]
        );
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (620, 684, false));
        assert_eq!(
            writes[blocks[1].first..blocks[1].first + blocks[1].count]
                .iter()
                .map(|w| w.scratch_off)
                .collect::<Vec<_>>(),
            vec![192, 224]
        );
        assert_eq!((blocks[2].start, blocks[2].end, blocks[2].has_overlap), (2000, 2016, false));
    }

    #[test]
    fn assemble_block_replays_snapshots_chronologically_and_bridges_gaps() {
        let heap_start = 0x2000_0000usize;
        // Simulated CPU title memory (mutated after snapshots to prove snapshot isolation).
        let mut title_mem = vec![0xAAu8; 64];
        // cards_own covers [40, 48): must never be bridged or read.
        let cards_own = vec![(heap_start + 40, heap_start + 48)];
        let mut scratch = Vec::new();
        let mut push_write = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // 0: [0..8) = 0x11
        let w0 = push_write(0, &[0x11; 8]);
        // 1: [4..12) = 0x22 (overlaps w0 on [4..8), must win)
        let w1 = push_write(4, &[0x22; 8]);
        // gap [12..20) in CPU title_mem = 0x77 (outside cards_own)
        title_mem[12..20].fill(0x77);
        // 2: [20..28) = 0x33
        let w2 = push_write(20, &[0x33; 8]);
        // 3: late write landing inside the gap [14..18) = 0x44 (must override gap read!)
        let w3 = push_write(14, &[0x44; 4]);
        // Touching write [28..32) = 0x55
        let w4 = push_write(28, &[0x55; 4]);
        // Separate write after cards_own [50..54) = 0x66
        let w5 = push_write(50, &[0x66; 4]);

        // Mutate title_mem at snapshotted offsets to prove snapshots (not live memory) win.
        title_mem[0..12].fill(0xEE);
        title_mem[14..18].fill(0xEE);
        title_mem[20..32].fill(0xEE);

        let mut writes = vec![w0, w1, w2, w3, w4, w5];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2, "cards_own must split the two blocks");
        assert_eq!((blocks[0].start, blocks[0].end), (0, 32));
        assert_eq!((blocks[1].start, blocks[1].end), (50, 54));

        let mut out = Vec::new();
        let mut gap_reads = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |at, dst| {
            gap_reads.push((at, at + dst.len() as u64));
            dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
        });
        // Only uncovered gaps [12..14) and [18..20) are read from title_mem (never [40..48)).
        assert_eq!(gap_reads, vec![(12, 14), (18, 20)]);
        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x11; 4]); // [0..4)
        expected.extend_from_slice(&[0x22; 8]); // [4..12) w1 overwrote w0 on [4..8)
        expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap from title_mem
        expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 snapshot wins over title_mem
        expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap from title_mem
        expected.extend_from_slice(&[0x33; 8]); // [20..28) w2
        expected.extend_from_slice(&[0x55; 4]); // [28..32) w4 touching
        assert_eq!(out, expected);
    }

    #[test]
    fn caps_coalesced_span_and_total_bridged_gap_budget() {
        let heap_start = 0x3000_0000usize;
        // 2,000 sparse 1-byte writes separated by COALESCE_GAP (512 B):
        // without caps this would amplify 2 KiB of scratch into a ~1 MiB single span!
        let mut writes: Vec<SmallWrite> = (0..2000u32)
            .map(|i| SmallWrite { at: u64::from(i) * (COALESCE_GAP + 1), scratch_off: i, len: 1 })
            .collect();
        let max_span = 64 << 10;
        let max_total_gap = 128 << 10;
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], COALESCE_GAP, max_span, max_total_gap, &mut blocks);
        let mut total_gap = 0u64;
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {}", b.end - b.start, max_span);
            let group = &writes[b.first..b.first + b.count];
            let payload: u64 = group.iter().map(|w| u64::from(w.len)).sum();
            total_gap += (b.end - b.start).saturating_sub(payload);
        }
        assert!(total_gap <= max_total_gap, "total bridged gap {total_gap} exceeded budget {max_total_gap}");
        assert!(blocks.len() > 2, "sparse writes must split once span/gap caps are hit");
    }

    #[test]
    fn retry_after_partial_flush_preserves_chronological_order() {
        let heap_start = 0x4000_0000usize;
        let mut scratch = Vec::new();
        let mut pending = Vec::new();
        let push = |pending: &mut Vec<SmallWrite>, scratch: &mut Vec<u8>, at: u64, bytes: &[u8]| {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            pending.push(SmallWrite { at, scratch_off: off, len: bytes.len() as u32 });
        };
        // 3 early blocks that will "flush" before Err(want)
        push(&mut pending, &mut scratch, 0, &[0x01; 16]);
        push(&mut pending, &mut scratch, 2000, &[0x02; 16]);
        push(&mut pending, &mut scratch, 4000, &[0x03; 16]);
        // 2 later blocks that stay pending after Err(want)
        push(&mut pending, &mut scratch, 10_000, &[0xAA; 16]);
        push(&mut pending, &mut scratch, 20_000, &[0xBB; 16]);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 5);
        // Simulate Err(want) on block index 3: keep remaining tail [3..].
        retain_unflushed_writes(&mut pending, blocks[3].first, blocks[3].start);
        assert_eq!(pending.len(), 2);

        // While the Feed lock is dropped for want.make(), another thread writes
        // newer bytes overlapping the pending write at 10_000.
        push(&mut pending, &mut scratch, 10_000, &[0xCC; 16]);

        coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (10_000, 10_016, true));

        let mut out = Vec::new();
        let group = &mut pending[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |_, _| unreachable!());
        assert_eq!(out, vec![0xCCu8; 16], "newer write arriving during retry must beat older pending snapshot");
    }

    #[test]
    fn overlapping_writes_across_max_span_boundary_keep_last_writer_wins() {
        let heap_start = 0x5000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
            let off = scratch.len() as u32;
            scratch.extend_from_slice(bytes);
            SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
        };
        // Older write straddling the max_span boundary [104..144) = 0x11
        let w_old = push(104, &[0x11; 40]);
        // Leading write [0..96) = 0x22
        let w_head = push(0, &[0x22; 96]);
        // Newer write [96..120) = 0x99 (touching w_head, overlapping w_old on [104..120))
        let w_new = push(96, &[0x99; 24]);

        let mut writes = vec![w_old, w_head, w_new];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);

        // Emitted blocks must be strictly disjoint so copy_runs never reorders overlaps.
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "emitted blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        // Apply all blocks sequentially to a simulated GPU buffer and verify byte-for-byte result.
        let mut gpu = vec![0u8; 160];
        let mut out = Vec::new();
        for b in &blocks {
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(&gpu[0..96], &[0x22; 96]);
        assert_eq!(&gpu[96..120], &[0x99; 24], "newer write must win over older write on [104..120)");
        assert_eq!(&gpu[120..144], &[0x11; 24]);

        let next = blocks.iter().find(|block| block.start == 128).unwrap();
        retain_unflushed_writes(&mut writes, next.first, next.start);
        compact_pending_writes(&mut writes, &mut scratch);
        assert_eq!(writes, [SmallWrite { at: 128, scratch_off: 0, len: 16 }]);
        assert_eq!(scratch, [0x11; 16]);
    }

    #[test]
    fn zero_max_gap_merges_only_overlapping_and_touching() {
        let heap_start = 0x6000_0000usize;
        let mut writes = vec![
            SmallWrite { at: 0, scratch_off: 0, len: 32 },
            SmallWrite { at: 16, scratch_off: 32, len: 32 },  // overlaps -> merges
            SmallWrite { at: 48, scratch_off: 64, len: 16 },  // touching -> merges
            SmallWrite { at: 65, scratch_off: 80, len: 16 },  // 1-byte gap -> MUST NOT merge when max_gap == 0
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2);
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 64, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (65, 81, false));
    }

    #[test]
    fn compact_pending_reclaims_flushed_scratch_and_preserves_order() {
        let mut scratch = Vec::new();
        scratch.extend_from_slice(&[0xFF; 100]); // dead flushed bytes [0..100)
        let off1 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x11; 8]);
        scratch.extend_from_slice(&[0xEE; 50]); // dead flushed bytes
        let off2 = scratch.len() as u32;
        scratch.extend_from_slice(&[0x22; 12]);

        // Unsorted by scratch_off (e.g. after coalesce_spans_into sorted by `at`)
        let mut pending = vec![
            SmallWrite { at: 10, scratch_off: off2, len: 12 },
            SmallWrite { at: 500, scratch_off: off1, len: 8 },
        ];
        compact_pending_writes(&mut pending, &mut scratch);
        assert_eq!(scratch.len(), 20);
        assert_eq!(pending[0], SmallWrite { at: 500, scratch_off: 0, len: 8 });
        assert_eq!(pending[1], SmallWrite { at: 10, scratch_off: 8, len: 12 });
        assert_eq!(&scratch[0..8], &[0x11; 8]);
        assert_eq!(&scratch[8..20], &[0x22; 12]);
    }

    #[test]
    fn partial_flush_rebuilds_both_edges_before_the_next_conflict_check() {
        let mut feed = super::EMPTY_FEED;
        feed.pending_small.extend([
            SmallWrite { at: 2, len: 4, scratch_off: 0 },
            SmallWrite { at: 30, len: 4, scratch_off: 4 },
            SmallWrite { at: 18, len: 2, scratch_off: 8 },
            SmallWrite { at: 10, len: 3, scratch_off: 10 },
        ]);
        feed.recompute_pending_bounds();
        assert_eq!((feed.pending_min_at, feed.pending_max_end), (2, 34));
        feed.pending_small.drain(..2);
        feed.recompute_pending_bounds();
        let hits = |from, to| pending_conflicts(
            &feed.pending_small, feed.pending_min_at, feed.pending_max_end, from, to, 0,
        );
        assert!(!hits(2, 6));
        assert!(hits(10, 11));
        assert!(!hits(13, 18));
        assert!(hits(19, 20));
        assert!(!hits(30, 34));
        feed.pending_small.clear();
        feed.recompute_pending_bounds();
        assert_eq!((feed.pending_min_at, feed.pending_max_end), (u64::MAX, 0));
    }

    #[test]
    fn pending_envelope_matches_full_scan_at_edges_and_in_holes() {
        let writes = [
            SmallWrite { at: 23, len: 2, scratch_off: 0 },
            SmallWrite { at: 6, len: 3, scratch_off: 2 },
            SmallWrite { at: 15, len: 1, scratch_off: 5 },
        ];
        for pad in [0u64, 1, 4, u64::MAX] {
            for from in 0u64..30 {
                for to in from + 1..=31 {
                    let lo = from.saturating_sub(pad);
                    let hi = to.saturating_add(pad);
                    let scan = writes.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo);
                    assert_eq!(pending_conflicts(&writes, 6, 25, from, to, pad), scan);
                }
            }
        }
    }

    #[test]
    fn pending_conflicts_skips_disjoint_large_writes_and_catches_overlap_or_gap() {
        let pending = vec![
            SmallWrite { at: 1000, scratch_off: 0, len: 64 },
            SmallWrite { at: 5000, scratch_off: 64, len: 32 },
        ];
        // Far away in both directions -> no flush needed (O(1) envelope skip)
        assert!(!pending_conflicts(&pending, 1000, 5032, 20_000, 30_000, 512));
        assert!(!pending_conflicts(&pending, 1000, 5032, 0, 400, 512));
        // Strictly outside pad (1064 + 512 = 1576) -> no conflict
        assert!(!pending_conflicts(&pending, 1000, 5032, 1576, 4488, 512));
        // Within pad of [1000, 1064) -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 1500, 4000, 512));
        // Direct overlap with [5000, 5032) even with pad == 0 -> conflict
        assert!(pending_conflicts(&pending, 1000, 5032, 5016, 12_000, 0));
    }

    #[test]
    fn clipped_pairs_match_capture_order_across_every_retry_boundary() {
        for (first, second) in [((5, 10), (0, 9)), ((0, 15), (0, 4)), ((0, 10), (6, 9)), ((0, 5), (9, 6))] {
            let mut data = Vec::new();
            let mut original = Vec::new();
            let mut expected = [0xAA; 15];
            for (at, len) in [first, second] {
                let off = data.len();
                data.extend((off..off + len).map(|i| i as u8));
                expected[at..at + len].copy_from_slice(&data[off..]);
                original.push(SmallWrite { at: at as u64, len: len as u32, scratch_off: off as u32 });
            }
            original.sort_unstable_by_key(|w| w.at);
            for cut in 1..=15 {
                let mut writes = original.clone();
                let mut scratch = data.clone();
                let mut buf = Vec::new();
                assemble_block(0, cut, &mut writes, &scratch, &mut buf, |_, dst| dst.fill(0xAA));
                assert_eq!(buf, expected[..cut as usize]);
                if cut == 15 {
                    continue;
                }
                retain_unflushed_writes(&mut writes, 0, cut);
                compact_pending_writes(&mut writes, &mut scratch);
                // A new snapshot arriving during retry must win over the clipped tails.
                writes.push(SmallWrite { at: cut, scratch_off: scratch.len() as u32, len: 1 });
                scratch.push(0xFF);
                let mut blocks = Vec::new();
                coalesce_spans_into(&mut writes, 0, &[], 4, 15, 4, &mut blocks);
                assert_eq!(blocks.len(), 1);
                assemble_block(cut, 15, &mut writes, &scratch, &mut buf, |_, dst| dst.fill(0xAA));
                assert_eq!(buf[0], 0xFF);
                assert_eq!(buf[1..], expected[cut as usize + 1..]);
            }
        }
    }

    #[test]
    fn overlap_sweep_matches_transitive_closure_and_exact_queue_boundaries() {
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut overlap, mut boundaries, mut spans) = (Vec::new(), Vec::new(), Vec::new());
        for round in 0..400 {
            let space = [64, 512, 4096, 65536][round % 4];
            let mut writes: Vec<_> = (0..1 + next() % 80)
                .map(|seq| ShardedSmallWrite {
                    at: next() % space,
                    seq,
                    len: 1 + (next() % 128) as u16,
                    scratch_off: seq as u32 * 128,
                    shard: (seq % 8) as u8,
                })
                .collect();
            let queued: Vec<_> = (0..next() % 20)
                .map(|_| {
                    let at = next() % space;
                    (at, at + 1 + next() % (space / 4), next() % 10)
                })
                .collect();
            let end = |w: &ShardedSmallWrite| w.at + u64::from(w.len);
            let min = writes.iter().map(|w| w.at).min().unwrap();
            let max = writes.iter().map(end).max().unwrap();
            // Independent fixed point: expand from directly conflicting byte
            // ranges until no remaining snapshot overlaps a marked range.
            let mut marks = Vec::new();
            let mut expected_seqs = std::collections::BTreeSet::new();
            for &(lo, hi, seq) in &queued {
                if writes.iter().any(|w| w.at < hi && end(w) > lo) {
                    marks.push((lo, hi));
                    expected_seqs.insert(seq);
                }
            }
            let mut clean = writes.clone();
            let mut moved = Vec::new();
            loop {
                let before = clean.len();
                clean.retain(|w| {
                    let hit = marks.iter().any(|&(lo, hi)| w.at < hi && end(w) > lo);
                    if hit {
                        marks.push((w.at, end(w)));
                        moved.push(*w);
                    }
                    !hit
                });
                if clean.len() == before {
                    break;
                }
            }
            partition_overlapping_small_writes(
                queued.into_iter(), &mut writes, min, max, &mut overlap, &mut boundaries, &mut spans,
            );
            writes.sort_unstable_by_key(|w| w.seq);
            overlap.sort_unstable_by_key(|w| w.seq);
            moved.sort_unstable_by_key(|w| w.seq);
            assert_eq!(writes, clean, "clean writes in round {round}");
            assert_eq!(overlap, moved, "overlaps in round {round}");
            assert!(boundaries.iter().copied().eq(expected_seqs), "boundaries in round {round}");
        }
    }

    #[test]
    fn fully_covered_burst_releases_excess_capacity_after_the_swap() {
        let mut writes = Vec::with_capacity(131_072);
        writes.push(ShardedSmallWrite { at: 8, seq: 2, scratch_off: 0, len: 16, shard: 0 });
        let mut overlap = Vec::with_capacity(16);
        let mut boundaries = Vec::new();
        partition_overlapping_small_writes(
            [(0, 24, 3), (8, 25, 1)].into_iter(),
            &mut writes,
            8,
            24,
            &mut overlap,
            &mut boundaries,
            &mut Vec::new(),
        );
        assert_eq!(boundaries, [1, 3]);
        assert!(writes.is_empty());
        assert_eq!(overlap.len(), 1);
        assert!(overlap.capacity() >= 131_072);
        clear_submit_batch(&mut writes);
        clear_submit_batch(&mut overlap);
        assert_eq!(writes.capacity(), 16);
        assert!(overlap.is_empty());
        assert_eq!(overlap.capacity(), 65_536);
    }

    #[test]
    fn newest_snapshot_is_borrowed_only_for_fully_covered_windows() {
        let scratches = [vec![1u8; 16], (0u8..16).collect()];
        let mut writes = [
            ShardedSmallWrite { at: 4, seq: 9, scratch_off: 2, len: 10, shard: 1 },
            ShardedSmallWrite { at: 0, seq: 3, scratch_off: 0, len: 16, shard: 0 },
        ];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, 0, &[], 0, 4, 0, &mut blocks);
        let mut sequence = GroupSequence::default();
        let mut buf = Vec::new();
        let mut expected = [1; 16];
        expected[4..14].copy_from_slice(&scratches[1][2..12]);
        assert_eq!(blocks.len(), 4);
        for block in &blocks {
            let (seq, bytes) = sequence.overlap_bytes(block, &mut writes, &scratches, &mut buf, |_, _| {
                panic!("unexpected gap")
            });
            let start = block.start as usize;
            assert_eq!(seq, 9);
            assert_eq!(bytes, &expected[start..start + 4]);
            if start == 4 || start == 8 {
                assert_eq!(bytes.as_ptr(), scratches[1][start - 2..].as_ptr());
            }
        }
    }

    #[test]
    fn split_windows_keep_the_shared_group_searchable_across_shards() {
        let cap = 2 * SMALL_MAX;
        let mut writes = Vec::new();
        let mut scratches = [Vec::new(), Vec::new()];
        let mut expected = vec![0xAA; cap * 3];
        // Start out of address order. Bridge one gap, then cross each
        // boundary with a snapshot and overwrite part of it from the other shard.
        let ranges = [
            (cap - 1, SMALL_MAX),
            (0, 16),
            (32, SMALL_MAX),
            (SMALL_MAX, SMALL_MAX),
            (cap, 8),
            (cap + SMALL_MAX - 2, SMALL_MAX),
            (2 * cap - 3, 40),
            (2 * cap - 3, 5),
        ];
        for (i, (at, len)) in ranges.into_iter().enumerate() {
            let shard = i % 2;
            let seq = i as u64 + 1;
            let buf = &mut scratches[shard];
            writes.push(ShardedSmallWrite {
                at: at as u64,
                seq,
                scratch_off: buf.len() as u32,
                len: len as u16,
                shard: shard as u8,
            });
            buf.resize(buf.len() + len, seq as u8);
            expected[at..at + len].fill(seq as u8);
        }

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, 0, &[], 16, cap as u64, 16, &mut blocks);
        assert_eq!(blocks.len(), 3);
        let mut out = Vec::new();
        let mut gaps = Vec::new();
        let mut sequence = GroupSequence::default();
        for block in &blocks {
            let group = &mut writes[block.first..block.first + block.count];
            assert!(group.is_sorted_by_key(|w| w.at));
            let (seq, bytes) = sequence.overlap_bytes(block, group, &scratches, &mut out, |at, dst| {
                gaps.push((at, dst.len()));
                dst.fill(0xAA);
            });
            assert_eq!(seq, 8);
            assert_eq!(bytes, &expected[block.start as usize..block.end as usize]);
        }
        assert_eq!(gaps, [(16, 16)]);
        // A following group of the same size must not inherit the previous maximum.
        for w in &mut writes {
            w.seq += 10;
        }
        assert_eq!(sequence.latest(writes.len(), &writes).seq, 18);
        assert_eq!(sequence.latest(2 * writes.len(), &writes[..1]).seq, writes[0].seq);
    }

    #[test]
    fn long_overlap_chain_stays_within_max_span_and_preserves_order() {
        let heap_start = 0x7000_0000usize;
        let max_span = 128u64;
        let mut scratch = Vec::new();
        let mut writes = Vec::new();
        let mut expected = vec![0u8; 512];

        // Build an overlapping staircase [0..448) > 3 * max_span, then add an
        // older write straddling a split boundary followed by a newer override.
        for i in 0..27u64 {
            let at = i * 16;
            let val = (i as u8).wrapping_add(1);
            let bytes = [val; 32];
            let off = scratch.len() as u32;
            scratch.extend_from_slice(&bytes);
            writes.push(SmallWrite { at, scratch_off: off, len: 32 });
            expected[at as usize..at as usize + 32].fill(val);
        }
        // Newer write straddling the 128-byte and 256-byte boundaries ([120..264)).
        let override_bytes = [0xFEu8; 144];
        let off = scratch.len() as u32;
        scratch.extend_from_slice(&override_bytes);
        writes.push(SmallWrite { at: 120, scratch_off: off, len: 144 });
        expected[120..264].fill(0xFE);

        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert!(blocks.len() >= 4, "long overlap chain must split into <= max_span windows");
        for pair in blocks.windows(2) {
            assert!(pair[0].end <= pair[1].start, "split blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
        }

        let mut gpu = vec![0u8; 512];
        let mut out = Vec::new();
        for b in &blocks {
            assert!(b.end - b.start <= max_span, "span {} exceeded cap {max_span}", b.end - b.start);
            let group = &mut writes[b.first..b.first + b.count];
            assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
            gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
        }
        assert_eq!(gpu, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_reads_before_the_first_flip_are_conservative_except_for_empty_reads() {
        assert!(!touches_cards_own(u64::MAX, 0));
        assert!(touches_cards_own(100, 4));
        assert!(touches_card_ranges(100, 4, &[]));
    }

    #[test]
    fn card_reads_use_half_open_ranges_and_reject_overflow() {
        let ranges = &[(100, 200), (300, 400)];
        assert!(!touches_card_ranges(220, 16, ranges));
        assert!(!touches_card_ranges(96, 4, ranges));
        assert!(!touches_card_ranges(200, 4, ranges));
        assert!(touches_card_ranges(96, 5, ranges));
        assert!(touches_card_ranges(199, 4, ranges));
        assert!(touches_card_ranges(320, 16, ranges));
        assert!(touches_card_ranges(u64::MAX - 1, 2, ranges));
        assert!(touches_card_ranges(u64::MAX, 1, ranges));
    }

    #[test]
    fn mapped_first_fill_tracks_submissions_before_heap_publication() {
        let heap = OnceLock::new();
        assert!(!track_heap_cuts(false, &heap));
        let mut cut = 0;
        if track_heap_cuts(true, &heap) {
            cut = 1;
        }
        let executed = 1;
        let mapped = first_fill(Some(0), 0, cut != executed, || Err("unexpected staging"));
        assert_eq!(mapped, Ok(true));
    }

    #[test]
    fn mapped_first_fill_stages_again_if_an_announcement_or_cut_intervened() {
        let mut staged = Vec::new();
        let mut title = 1;
        let snapshot = Some(4);
        let mut try_fill = |version, announcements, post_cut, data| {
            first_fill(version, announcements, post_cut, || {
                staged.push(data);
                Ok::<_, ()>(())
            })
        };
        assert_eq!(try_fill(snapshot, 4, false, title), Ok(true));
        title = 2;
        assert_eq!(try_fill(snapshot, 5, false, title), Ok(false));
        assert_eq!(try_fill(Some(5), 5, true, title), Ok(false));
        assert_eq!(try_fill(None, 5, false, title), Ok(false));
        assert_eq!(staged, [2, 2, 2]);
        assert_eq!(first_fill(snapshot, 5, false, || Err("need staging")), Err("need staging"));
    }

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn outside_stack_first_matches_reference_and_avoids_heap_alloc() {
        // Common no-overlap fast path: 0 heap allocation.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.spilled.capacity(), 0);
        assert_eq!(pieces.into_iter().collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).into_iter().collect::<Vec<_>>().is_empty());
        assert!(outside(0x3000, 0x3000, &skip).into_iter().collect::<Vec<_>>().is_empty());

        // Spill past OUTSIDE_INLINE (7 disjoint pieces).
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).into_iter().collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.iter().copied().collect();
            let got_into: Vec<_> = pieces.into_iter().collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
            assert_eq!(got_into, expected);
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies_and_tracks_pieces() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, 1, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, 1, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, 1, None, 256, 1280, 256), None);
        // Piece count saturation guard.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, u32::MAX, Some(0), 256, 1280, 256), None);

        // Simulate a stream of cuts and verify total `pieces` equals total cuts (preserving Staging::waiting).
        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_cuts = 0u32;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_cuts += 1;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, Some(0), offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len, pieces: 1 });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.pieces).sum::<u32>(), total_cuts);
    }

    #[test]
    fn staging_taken_decremented_once_per_coalesced_cut() {
        // Mirrors `Staging::cut_current` (+1 waiting per cut) and `Staging::taken`
        // (-1 waiting per call) across 2 arenas plus standalone (`arena: None`) cuts,
        // exercising the exact `take_queued_pieces` drain helper used by `send`.
        struct Entry {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
            pieces: u32,
        }

        let mut waiting = [0u32; 2];
        let mut cuts_per_arena = [0u32; 2];
        let mut standalone_cuts = 0u32;
        let mut arena_off = [0u64; 2];
        let mut queued: Vec<Entry> = Vec::new();

        let mut push_cut = |arena: Option<usize>, at: u64, len: u64| {
            let offset = match arena {
                Some(i) => {
                    waiting[i] += 1;
                    cuts_per_arena[i] += 1;
                    let off = arena_off[i];
                    arena_off[i] += len.max(1).next_multiple_of(16);
                    off
                }
                None => {
                    standalone_cuts += 1;
                    0
                }
            };
            if let Some(prev) = queued.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, prev.pieces, arena, offset, at, len)
            {
                prev.len = merged_len;
                prev.pieces += 1;
            } else {
                queued.push(Entry { arena, offset, at, len, pieces: 1 });
            }
        };

        // 5 contiguous cuts in arena 0 -> coalesced into 1 entry with pieces == 5.
        for i in 0..5u64 {
            push_cut(Some(0), 0x1000 + i * 256, 256);
        }
        // Standalone cut (`arena: None`) -> never merges.
        push_cut(None, 0x1500, 256);
        // 4 contiguous cuts in arena 1 -> coalesced into 1 entry with pieces == 4.
        for i in 0..4u64 {
            push_cut(Some(1), 0x4000 + i * 512, 512);
        }
        // Non-16-aligned tail merges into the preceding aligned run, while the cut
        // AFTER it (offset padded to 16 bytes) does NOT merge across the 12-byte pad.
        push_cut(Some(1), 0x4800, 20);
        push_cut(Some(1), 0x4814, 64);

        assert_eq!(queued.len(), 4);
        assert_eq!(queued[0].pieces, 5);
        assert_eq!(queued[1].pieces, 1);
        assert_eq!(queued[2].pieces, 5);
        assert_eq!(queued[3].pieces, 1);
        assert_eq!(waiting, [5, 6]);

        let mut taken_per_arena = [0u32; 2];
        let mut taken_none = 0u32;
        take_queued_pieces(
            &queued,
            |e| (e.arena, e.pieces),
            |arena| match arena {
                Some(i) => {
                    assert!(waiting[i] > 0, "Staging::taken underflow on arena {i}");
                    waiting[i] -= 1;
                    taken_per_arena[i] += 1;
                }
                None => taken_none += 1,
            },
        );
        assert_eq!(waiting, [0, 0]);
        assert_eq!(taken_per_arena, cuts_per_arena);
        assert_eq!(taken_none, standalone_cuts);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }

    #[derive(Clone, Copy, Debug)]
    struct Card {
        seq: u64,
        at: usize,
        len: usize,
        value: u8,
    }

    fn apply(card: &mut [u8], copies: &[Card]) {
        for c in copies {
            card[c.at..c.at + c.len].fill(c.value);
        }
    }

    #[test]
    fn copies_from_separate_shards_reach_the_card_in_the_order_they_were_numbered() {
        let steps: [(usize, usize, usize); 12] = [
            (1, 0, 32),
            (2, 8, 16),
            (0, 4, 8),
            (3, 0, 4),
            (1, 12, 8),
            (2, 0, 64),
            (3, 30, 10),
            (0, 16, 16),
            (1, 31, 1),
            (3, 2, 4),
            (2, 40, 8),
            (1, 44, 20),
        ];
        let mut queues: [Vec<Card>; 4] = Default::default();
        let mut in_order = Vec::new();
        for (step, &(queue, at, len)) in steps.iter().enumerate() {
            let c = Card { seq: next_seq(), at, len, value: step as u8 + 1 };
            queues[queue].push(c);
            in_order.push(c);
        }

        let mut expected = [0u8; 64];
        apply(&mut expected, &in_order);

        let [feed, a, b, c] = queues;
        let mut unmerged = feed.clone();
        unmerged.extend(a.iter().chain(&b).chain(&c).copied());
        let mut naive = [0u8; 64];
        apply(&mut naive, &unmerged);
        assert_ne!(naive, expected, "the steps must overlap so that the order shows");

        let mut drained = feed;
        merge_in_seq(&mut drained, [a, b, c], |c| c.seq);
        assert_eq!(drained.len(), steps.len());
        assert!(drained.windows(2).all(|w| w[0].seq < w[1].seq));
        let values: Vec<u8> = drained.iter().map(|c| c.value).collect();
        assert_eq!(values, (1..=steps.len() as u8).collect::<Vec<_>>());
        let mut card = [0u8; 64];
        apply(&mut card, &drained);
        assert_eq!(card, expected);
    }

    #[derive(Clone, Debug)]
    struct Run {
        seq: u64,
        at: usize,
        bytes: Vec<u8>,
    }

    fn queue_run(queue: &mut Vec<Run>, seq: u64, at: usize, bytes: &[u8]) -> bool {
        let merged = merge_if_next(queue, seq, |r| r.seq, |prev| {
            if prev.at + prev.bytes.len() == at {
                prev.bytes.extend_from_slice(bytes);
                true
            } else {
                false
            }
        });
        if !merged {
            queue.push(Run { seq, at, bytes: bytes.to_vec() });
        }
        merged
    }

    #[test]
    fn a_merge_never_puts_a_copy_ahead_of_one_numbered_before_it() {
        for c_first in [true, false] {
            let mut one = Vec::new();
            let mut two = Vec::new();
            let a = 0;
            assert!(!queue_run(&mut one, a, 0, &[1; 8]));
            let (c, b) = if c_first { (1, 2) } else { (2, 1) };
            assert!(!queue_run(&mut two, b, 8, &[2; 8]));
            assert_eq!(queue_run(&mut one, c, 8, &[3; 8]), c_first, "C merges into A only when numbered next after it");

            let mut drained = one;
            merge_in_seq(&mut drained, [two], |r| r.seq);
            assert!(drained.windows(2).all(|w| w[0].seq < w[1].seq));
            let mut card = [0u8; 16];
            for r in &drained {
                card[r.at..r.at + r.bytes.len()].copy_from_slice(&r.bytes);
            }
            let last = if c_first { 2 } else { 3 };
            assert_eq!(card[..8], [1; 8]);
            assert_eq!(card[8..], [last; 8], "c_first {c_first}: the copy numbered last must win");
        }
    }

    #[test]
    fn copies_numbered_under_shard_locks_on_many_threads_merge_into_one_order() {
        const THREADS: usize = 8;
        const EACH: usize = 2_000;
        let shards: Vec<Mutex<Vec<(Card, usize, usize)>>> = (0..THREADS / 2).map(|_| Mutex::new(Vec::new())).collect();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let shard = &shards[t % shards.len()];
                s.spawn(move || {
                    for i in 0..EACH {
                        let mut q = shard.lock().unwrap();
                        let c = Card { seq: next_seq(), at: (i % 7) * 2, len: 8, value: (t * 31 + i) as u8 };
                        q.push((c, t, i));
                    }
                });
            }
        });
        let mut queues: Vec<Vec<(Card, usize, usize)>> = shards.into_iter().map(|m| m.into_inner().unwrap()).collect();
        let mut drained = queues.remove(0);
        merge_in_seq(&mut drained, queues, |x| x.0.seq);

        assert_eq!(drained.len(), THREADS * EACH);
        assert!(drained.windows(2).all(|w| w[0].0.seq < w[1].0.seq));
        let mut next = [0usize; THREADS];
        for &(_, t, i) in &drained {
            assert_eq!(i, next[t], "thread {t}'s copies out of its own order");
            next[t] += 1;
        }
        let copies: Vec<Card> = drained.iter().map(|x| x.0).collect();
        let mut card = [0u8; 24];
        apply(&mut card, &copies);
        for (byte, &got) in card.iter().enumerate() {
            let last = copies.iter().filter(|c| (c.at..c.at + c.len).contains(&byte)).max_by_key(|c| c.seq);
            assert_eq!(got, last.map_or(0, |c| c.value), "byte {byte}");
        }
    }

    #[test]
    fn only_the_last_writer_signals_a_registered_waiter() {
        let waiters = WriterWaiters(AtomicUsize::new(1));
        let writing = AtomicUsize::new(2);
        waiters.finish(&writing, |_| panic!("another copy is pending"));
        let mut signal = None;
        waiters.finish(&writing, |address| signal = Some(address));
        assert_eq!(signal, Some(writing.as_ptr().cast_const().cast()));

        waiters.0.store(0, Ordering::Relaxed);
        writing.store(1, Ordering::Relaxed);
        waiters.finish(&writing, |_| panic!("no submitter is waiting"));
    }

    #[test]
    fn waiting_submitters_need_the_last_writer_even_after_an_early_wake() {
        let waiters = WriterWaiters(AtomicUsize::new(0));
        let writing = AtomicUsize::new(2);
        let copied = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let submit = || {
                waiters.wait(&writing);
                copied.load(Ordering::Relaxed)
            };
            let first = scope.spawn(submit);
            let second = scope.spawn(submit);
            let start = std::time::Instant::now();
            while waiters.0.load(Ordering::Acquire) != 2 && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            let registered = waiters.0.load(Ordering::Acquire);
            copied.store(1, Ordering::Relaxed);
            waiters.finish(&writing, crate::fence::wake_address);
            crate::fence::wake_address(writing.as_ptr().cast());
            std::thread::sleep(std::time::Duration::from_millis(3));
            let remaining = waiters.0.load(Ordering::Acquire);
            copied.store(2, Ordering::Relaxed);
            waiters.finish(&writing, crate::fence::wake_address);
            assert_eq!((registered, remaining), (2, 2));
            assert_eq!(first.join().unwrap(), 2);
            assert_eq!(second.join().unwrap(), 2);
        });
        // The last writer can also finish before registration.
        waiters.wait(&writing);
        assert_eq!(waiters.0.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn every_copy_taken_has_its_bytes_once_writers_done_returns() {
        const WRITERS: usize = 6;
        const EACH: usize = 400;
        const LEN: usize = 16 * 1024;
        struct Taken {
            dst: usize,
            value: u8,
        }
        let sources: Vec<Vec<u8>> = (0..WRITERS).map(|t| vec![t as u8 + 1; LEN]).collect();
        let mut uploads: Vec<Vec<u8>> = (0..WRITERS * EACH).map(|_| vec![0u8; LEN]).collect();
        let dsts: Vec<usize> = uploads.iter_mut().map(|u| u.as_mut_ptr() as usize).collect();
        let shards: Vec<Mutex<Vec<Taken>>> = (0..WRITERS).map(|_| Mutex::new(Vec::new())).collect();
        let stop = AtomicBool::new(false);
        let mut checked = 0usize;
        std::thread::scope(|s| {
            let writers: Vec<_> = (0..WRITERS)
                .map(|t| {
                    let (shards, sources, dsts) = (&shards, &sources, &dsts);
                    s.spawn(move || {
                        let writing = &SHARD_WRITING[t].0;
                        for i in 0..EACH {
                            let dst = dsts[t * EACH + i];
                            let pending = {
                                let mut q = shards[t].lock().unwrap();
                                let generation = GENERATION.load(Ordering::Relaxed) & 1;
                                writing[generation].fetch_add(1, Ordering::AcqRel);
                                q.push(Taken { dst, value: t as u8 + 1 });
                                Pending { src: sources[t].as_ptr() as usize, dst: dst as *mut u8, len: LEN, writer: &writing[generation] }
                            };
                            pending.take();
                        }
                    })
                })
                .collect();
            let submitter = s.spawn(|| {
                let mut seen = 0usize;
                while !stop.load(Ordering::Acquire) || seen < WRITERS * EACH {
                    let (taken, generation) = {
                        let mut held: Vec<_> = shards.iter().map(|m| m.lock().unwrap()).collect();
                        let generation = next_generation();
                        let taken: Vec<Taken> = held.iter_mut().flat_map(|q| std::mem::take(&mut **q)).collect();
                        (taken, generation)
                    };
                    writers_done(generation);
                    for c in &taken {
                        // SAFETY: an upload of `LEN` bytes, kept for the test.
                        let bytes = unsafe { std::slice::from_raw_parts(c.dst as *const u8, LEN) };
                        assert!(bytes.iter().all(|&b| b == c.value), "a copy taken before its bytes were all written");
                    }
                    seen += taken.len();
                    std::thread::yield_now();
                }
                seen
            });
            for w in writers {
                w.join().unwrap();
            }
            stop.store(true, Ordering::Release);
            checked = submitter.join().unwrap();
        });
        assert_eq!(checked, WRITERS * EACH);
        drop(uploads);
    }

    #[test]
    fn sharded_coalesce_preserves_cross_shard_seq_order_and_cards_own_boundaries() {
        let heap_start = 0x4000_0000usize;
        let mut title_mem = vec![0xAAu8; 128];
        title_mem[12..20].fill(0x77);
        let cards_own = vec![(heap_start + 40, heap_start + 48)];

        // Two independent shard scratch buffers
        let mut scratches = vec![Vec::<u8>::new(), Vec::<u8>::new()];
        let mut push = |shard: u8, seq: u64, at: u64, bytes: &[u8]| -> ShardedSmallWrite {
            let buf = &mut scratches[usize::from(shard)];
            let off = buf.len() as u32;
            buf.extend_from_slice(bytes);
            ShardedSmallWrite { at, seq, scratch_off: off, len: bytes.len() as u16, shard }
        };

        // Shard 1 writes [4..12) at seq 20 (LATER than shard 0's seq 10, even though
        // shard 1's scratch_off is 0 and shard 0's scratch_off is 0!)
        let w0 = push(0, 10, 0, &[0x11; 8]);
        let w1 = push(1, 20, 4, &[0x22; 8]);
        // Shard 0 writes [20..28) at seq 25 (bridges [12..20) outside cards_own)
        let w2 = push(0, 25, 20, &[0x33; 8]);
        // Shard 1 writes [14..18) at seq 30 (lands inside gap, must beat gap read!)
        let w3 = push(1, 30, 14, &[0x44; 4]);
        // Shard 0 writes [4..8) AGAIN at seq 35 (later than shard 1's seq 20!)
        let w4 = push(0, 35, 4, &[0x55; 4]);
        // Shard 1 writes [50..58) across cards_own [40..48) -> must split
        let w5 = push(1, 40, 50, &[0x66; 8]);

        let mut writes = vec![w5, w3, w1, w4, w0, w2];
        let mut blocks = Vec::new();
        coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
        assert_eq!(blocks.len(), 2, "cards_own must prevent bridging [28..50)");
        assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 28, true));
        assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (50, 58, false));

        let mut out = Vec::new();
        let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
        assemble_block_with(
            blocks[0].start,
            blocks[0].end,
            group,
            &mut out,
            |w| {
                let s = &scratches[usize::from(w.shard)];
                &s[w.scratch_off as usize..w.scratch_off as usize + usize::from(w.len)]
            },
            |at, dst| dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]),
        );

        let mut expected = Vec::new();
        expected.extend_from_slice(&[0x11; 4]); // [0..4)  w0 (seq 10)
        expected.extend_from_slice(&[0x55; 4]); // [4..8)  w4 (seq 35) beat w1 (seq 20) & w0 (seq 10)
        expected.extend_from_slice(&[0x22; 4]); // [8..12) w1 (seq 20)
        expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap
        expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 (seq 30) beat bridged gap
        expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap
        expected.extend_from_slice(&[0x33; 8]); // [20..28) w2 (seq 25)
        assert_eq!(out, expected);
    }

    #[test]
    fn sharded_epoch_partitioning_matches_strict_seq_order_with_interleaved_large_writes() {
        // Simulate interleaved small writes (across 2 shards) and large writes:
        //   seq 10: small [0..16) = 0x11
        //   seq 20: LARGE [8..24) = 0xAA  (overlaps small!)
        //   seq 30: small [16..32) = 0x22 (overlaps LARGE on [16..24)!)
        //   seq 35: small [0..4)   = 0x33 (overlaps earlier small on [0..4))
        //   seq 40: LARGE [40..60) = 0xBB (disjoint from all small writes)
        let mut scratches = vec![Vec::<u8>::new(), Vec::<u8>::new()];
        let mut push = |shard: u8, seq: u64, at: u64, bytes: &[u8]| -> ShardedSmallWrite {
            let buf = &mut scratches[usize::from(shard)];
            let off = buf.len() as u32;
            buf.extend_from_slice(bytes);
            ShardedSmallWrite { at, seq, scratch_off: off, len: bytes.len() as u16, shard }
        };
        let mut small = vec![
            push(0, 35, 0, &[0x33; 4]),
            push(1, 30, 16, &[0x22; 16]),
            push(0, 10, 0, &[0x11; 16]),
        ];
        // Large write metadata: (seq, at, len, byte)
        let larges: Vec<(u64, u64, u64, u8)> = vec![(20, 8, 16, 0xAA), (40, 40, 20, 0xBB)];

        // Compute exact reference by replaying every event in strict seq order.
        let mut expected = [0u8; 64];
        expected[0..16].fill(0x11);  // seq 10
        expected[8..24].fill(0xAA);  // seq 20
        expected[16..32].fill(0x22); // seq 30
        expected[0..4].fill(0x33);   // seq 35
        expected[40..60].fill(0xBB); // seq 40

        // Partition small writes around conflicting large seq = 20 (seq 40 does not overlap [0..32))
        let mut boundaries = Vec::new();
        let mut overlapping = Vec::new();
        partition_overlapping_small_writes(
            larges.iter().map(|&(seq, at, len, _)| (at, at + len, seq)),
            &mut small,
            0,
            32,
            &mut overlapping,
            &mut boundaries,
            &mut Vec::new(),
        );
        assert!(small.is_empty());
        assert_eq!(boundaries, [20]);
        let mut small = overlapping;
        small.sort_unstable_by_key(|w| w.seq);
        let mut emitted: Vec<(u64, u64, Vec<u8>)> = Vec::new();
        for &(seq, at, len, val) in &larges {
            emitted.push((seq, at, vec![val; len as usize]));
        }
        let mut blocks = Vec::new();
        let mut emit_epoch = |slice: &mut [ShardedSmallWrite]| {
            coalesce_spans_into(slice, 0, &[], 0, MAX_SPAN_BYTES, 0, &mut blocks);
            for b in &blocks {
                let group = &mut slice[b.first..b.first + b.count];
                let block_seq = group.iter().map(|w| w.seq).max().unwrap();
                let mut buf = Vec::new();
                assemble_block_with(
                    b.start,
                    b.end,
                    group,
                    &mut buf,
                    |w| {
                        let s = &scratches[usize::from(w.shard)];
                        &s[w.scratch_off as usize..w.scratch_off as usize + usize::from(w.len)]
                    },
                    |_, _| panic!("max_gap=0 must never read gaps"),
                );
                emitted.push((block_seq, b.start, buf));
            }
        };
        let mut cur = 0;
        for &boundary in &boundaries {
            let split = cur + small[cur..].partition_point(|w| w.seq < boundary);
            if split > cur {
                emit_epoch(&mut small[cur..split]);
            }
            cur = split;
        }
        if cur < small.len() {
            emit_epoch(&mut small[cur..]);
        }
        emitted.sort_unstable_by_key(|e| e.0);
        let mut actual = [0u8; 64];
        for (_, at, bytes) in emitted {
            actual[at as usize..at as usize + bytes.len()].copy_from_slice(&bytes);
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn heap_range_is_unavailable_until_the_end_is_published() {
        let bounds = [AtomicU64::new(0), AtomicU64::new(0)];
        bounds[0].store(0x7400000, Ordering::Release);
        assert_eq!(published_range(&bounds), (0, 0));
        bounds[1].store(0x7500000, Ordering::Release);
        let (base, end) = published_range(&bounds);
        assert_eq!(end, 0x7500000);
        assert_eq!(0x7400020 - base, 32);
    }

    #[test]
    fn append_taken_copies_into_spare_capacity_preserving_prefix() {
        let mut scratch = Vec::with_capacity(64);
        scratch.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        let src = [0x11u8, 0x22, 0x33, 0x44, 0x55];
        let off = append_taken(&mut scratch, src.as_ptr() as usize, src.len());
        assert_eq!(off, 3);
        assert_eq!(scratch, [0xAA, 0xBB, 0xCC, 0x11, 0x22, 0x33, 0x44, 0x55]);
    }

    #[test]
    fn merge_in_seq_preserves_single_source_order_and_merges_multiple() {
        let mut single: Vec<(u64, u8)> = Vec::new();
        merge_in_seq(&mut single, [vec![(10, 1), (20, 2), (30, 3)], vec![]], |x| x.0);
        assert_eq!(single, [(10, 1), (20, 2), (30, 3)]);

        let mut multi = vec![(10, 1), (30, 3)];
        merge_in_seq(&mut multi, [vec![(20, 2)], vec![(5, 0), (25, 4)]], |x| x.0);
        assert_eq!(multi, [(5, 0), (10, 1), (20, 2), (25, 4), (30, 3)]);
    }
}
