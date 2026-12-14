//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes). File sources share a staging budget.
//! One oversized read can run alone. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! A BCPack request from a file is served from the decoded-result store
//! when it holds the same request's bytes, and its decoded bytes are kept
//! there when not ([`store`]). Plain zlib reads may reuse decoded bytes in RAM.
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;

mod inflate_cache;
mod scratch;
mod stats;
mod store;

use scratch::Scratch;
use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(archive = basename(&name), %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::debug!(archive = basename(&name), iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(file, id));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

fn staging_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_DSTORAGE_STAGING_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.clamp(16, 1024) << 20)
    })
}

/// Machine-adaptive staging floor (bytes) so area-load decode bursts are not
/// throttled to the console's 32 MiB limit on PCs with sufficient RAM.
fn staging_floor(ram_gib: Option<u64>) -> u64 {
    match ram_gib {
        Some(gb) if gb >= 20 => 128 << 20,
        Some(gb) if gb >= 14 => 64 << 20,
        Some(_) => STAGING,
        None => 64 << 20,
    }
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let floor = staging_floor(total_ram_gib());
    let effective = staging_override().unwrap_or_else(|| u64::from(size).max(floor));
    tracing::debug!(requested = size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.set_staging(effective);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    generation: u64,
    file: std::fs::File,
    // FILE_SHARE_READ excludes writers for this open. Keep the length off
    // the workers' hot path along with the store's file identity.
    length: Option<u64>,
    /// Per-worker reopened handles so concurrent `seek_read` calls don't
    /// serialize on Windows' kernel `FILE_OBJECT` lock (#3951, ~4x faster).
    readers: Mutex<Vec<std::fs::File>>,
    no_readers: AtomicBool,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
}

impl File {
    fn new(file: std::fs::File, id: Option<store::FileId>) -> Self {
        static NEXT_OPEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            generation: NEXT_OPEN.fetch_add(1, Ordering::Relaxed),
            length: file.metadata().ok().map(|m| m.len()),
            file,
            readers: Mutex::new(Vec::new()),
            no_readers: AtomicBool::new(false),
            id,
        }
    }

    fn reader(&self) -> Option<std::fs::File> {
        if let Some(reader) = self.readers.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Some(reader);
        }
        if self.no_readers.load(Ordering::Relaxed) {
            return None;
        }
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
        const GENERIC_READ: u32 = 0x8000_0000;
        // SAFETY: `self.file` is an open handle; the reopened handle is owned by us.
        let handle = unsafe { ReOpenFile(self.file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            if !self.no_readers.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %std::io::Error::last_os_error(), "dstorage: ReOpenFile failed; using shared handle");
            }
            return None;
        }
        // SAFETY: freshly opened handle owned exclusively by this `File`.
        Some(unsafe { std::fs::File::from_raw_handle(handle) })
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 4] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start_read` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A worker waited for staging space since the last wake.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 4],
    now: u64,
    lane_now: [u64; 4],
    /// Only primary jobs count toward urgent-read contention.
    primary_workers: usize,
    busy_primaries: usize,
    /// No backlog probes when no burst worker started.
    burst_threshold: Option<usize>,
    /// Threads currently waiting on `Scheduler::finished` (`queue` full / `close_lane`).
    finished_waiters: usize,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Later reads admitted while the front read could not fit.
    bypasses: usize,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, QueuedRequest, Stamp, Option<Destination>)>,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    burst: bool,
    request: QueuedRequest,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

#[cfg(windows)]
fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` is initialized to the struct size and Windows fills the buffer.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem.ullTotalPhys >> 30)
}

#[cfg(not(windows))]
fn total_ram_gib() -> Option<u64> {
    None
}

/// Physical-RAM worker tiers for DirectStorage decompression workers.
///
/// RAM shared with pipeline compilation, staging and per-worker decode
/// buffers limits the default worker pool. Explicit worker overrides
/// still take precedence.
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(_) => 8,
        None => 8,
    }
}

fn dstorage_workers_for(ram_gib: Option<u64>, parallelism: usize) -> usize {
    // Cap default workers at 8 on 12+ logical threads (avoiding 12/16/24-worker
    // contention during area loads) while scaling down on smaller CPUs/RAM.
    let cpu_cap = if parallelism >= 12 {
        8
    } else if parallelism >= 8 {
        (parallelism / 2).max(4)
    } else {
        parallelism.max(1)
    };
    cpu_cap.min(memory_cap(ram_gib))
}

// On smaller CPUs a burst of ordinary reads can occupy every logical
// processor alongside title recording and list translation. Leave dedicated E-core
// placement and explicit worker overrides alone. Two workers on a 6C/12T
// host kept the camera transition smooth even on the initial cache miss.
fn streaming_workers(base: usize, parallelism: usize, ecores: usize) -> usize {
    if ecores >= 4 {
        base.min(ecores)
    } else if parallelism <= 12 {
        base.min(2)
    } else {
        base
    }
}

/// Low-priority overflow workers on smaller non-hybrid CPUs (<=12 threads,
/// e.g. 6C/12T) where `streaming_workers` caps primary workers to 2. They stay
/// asleep during light streaming and wake at `BELOW_NORMAL` priority during
/// cold-driving bursts or when High/Realtime lanes wait behind busy primaries.
fn burst_workers_for(base: usize, primary: usize, ecores: usize) -> usize {
    if ecores >= 4 {
        0
    } else {
        base.saturating_sub(primary).min(2)
    }
}

/// Opt in to matching the list translators on busy CPUs (@marquezinii, #1276).
/// Unset and unknown values keep normal priority without reading translator settings.
#[cfg(any(windows, test))]
fn worker_priority(asked: Option<&str>, translators: impl FnOnce() -> i32) -> i32 {
    let opt_in = ["match", "above", "1", "on"];
    if asked.map(str::trim).is_some_and(|v| opt_in.iter().any(|s| v.eq_ignore_ascii_case(s))) {
        translators().max(0)
    } else {
        0
    }
}

/// Spend the available spawn attempts on primaries first. A failed attempt
/// must never leave a surviving worker gated on burst demand or priority.
fn spawn_workers(
    primary: usize,
    burst: usize,
    mut spawn: impl FnMut(usize, bool) -> bool,
) -> Option<(usize, usize)> {
    let mut started = 0;
    for i in 0..primary + burst {
        if spawn(i, started >= primary) {
            started += 1;
        }
    }
    (started != 0).then_some((started.min(primary), started.saturating_sub(primary)))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Scheduler> = OnceLock::new();
    static STARTED: OnceLock<Option<&'static Scheduler>> = OnceLock::new();
    *STARTED.get_or_init(|| {
        let scheduler = SCHEDULER.get_or_init(|| Scheduler {
            lanes: Mutex::new(Lanes {
                lanes: HashMap::new(),
                next_id: 0,
                next_seq: 0,
                staged: 0,
                staging: staging_override().unwrap_or_else(|| staging_floor(total_ram_gib())),
                starved: false,
                clock: [0; 4],
                now: 0,
                lane_now: [0; 4],
                primary_workers: 0,
                busy_primaries: 0,
                burst_threshold: None,
                finished_waiters: 0,
            }),
            work: Condvar::new(),
            finished: Condvar::new(),
        });
        let parallelism = std::thread::available_parallelism().map_or(4, |n| n.get());
        let ecores = crate::modules::placement::background_ecores_count();
        let explicit = std::env::var("LARP_DSTORAGE_WORKERS")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_WORKERS"))
            .ok()
            .and_then(|n| n.trim().parse::<usize>().ok());
        let (workers, burst) = match explicit {
            Some(n) => (n.clamp(1, 64), 0),
            None => {
                let base = dstorage_workers_for(total_ram_gib(), parallelism);
                let primary = streaming_workers(base, parallelism, ecores);
                (primary, burst_workers_for(base, primary, ecores))
            }
        };
        let (started, burst_started) = spawn_workers(workers, burst, |i, helper| {
            let name = if helper { format!("dstorage burst {i}") } else { format!("dstorage {i}") };
            std::thread::Builder::new().name(name).spawn(move || work(scheduler, helper)).is_ok()
        })?;
        {
            let mut lanes = scheduler.lock();
            lanes.primary_workers = started;
            lanes.burst_threshold = (burst_started > 0).then_some((started * 2).max(4));
        }
        tracing::info!(
            workers = started,
            requested = workers,
            burst = burst_started,
            "dstorage: workers"
        );
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
        Some(scheduler)
    })
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn set_staging(&self, size: u64) {
        let mut lanes = self.lock();
        let previous = std::mem::replace(&mut lanes.staging, size);
        if size > previous {
            self.wake_staging(&mut lanes);
        }
    }

    fn wake_staging(&self, lanes: &mut Lanes) {
        if std::mem::take(&mut lanes.starved) {
            self.work.notify_all();
        }
    }
}

/// Keeps BCPack requests' decoded bytes in `dir` (a folder of the cache)
/// across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

/// A worker: runs the next read of the most deserving queue.
/// `burst` workers run at below-normal priority and only wake under backlog or
/// high-priority contention so light streaming keeps primary-only CPU usage.
fn work(scheduler: &'static Scheduler, burst: bool) {
    crate::modules::placement::bind_background_ecores(true);
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        let priority = if burst {
            THREAD_PRIORITY_BELOW_NORMAL
        } else {
            static PRIORITY: OnceLock<i32> = OnceLock::new();
            *PRIORITY.get_or_init(|| {
                let asked = std::env::var("LARP_DSTORAGE_PRIORITY").ok();
                worker_priority(asked.as_deref(), larp_gpu::list::translator_priority)
            })
        };
        // SAFETY: the pseudo-handle refers to this worker.
        if unsafe { SetThreadPriority(GetCurrentThread(), priority) } == 0 {
            let error = std::io::Error::last_os_error();
            tracing::warn!(priority, burst, %error, "dstorage: setting worker priority failed");
        }
    }
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start_for(burst, &scheduler.work) else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        stats::started(job.queued);
        let result = execute(&job.request, job.into.as_ref());
        // Release source staging budget before synchronous mip landing so another
        // queued read can enter staging without waiting on GPU upload scheduling.
        if matches!(job.into, Some(Destination::Buffer(_))) && job.staging > 0 {
            let mut lanes = scheduler.lock();
            lanes.release_staging(&mut job);
            scheduler.wake_staging(&mut lanes);
        }
        // A read into a mip handle's transient buffer: its bytes are in
        // (or failed), and the buffer it completes is detiled and its copy
        // queued here, before the status entry after it is written
        // (`Lanes::finish`): a view the title writes after the status never
        // names a level whose copy is not queued. Its hold on the buffer's
        // memory goes with it.
        if let Some(into) = job.into.take() {
            larp_gpu::mips::landed(into, result.is_ok());
        }
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        // Release the file handle before taking the scheduler lock and before
        // `Lanes::finish` publishes status completion (larp #5461).
        job.request.release_file();
        lanes = scheduler.lock();
        lanes.finish(&job, result.map(drop));
        scheduler.wake_staging(&mut lanes);
        if lanes.finished_waiters > 0 {
            scheduler.finished.notify_all();
        }
    }
}

impl Lanes {
    /// Burst workers only admit work when queued reads build up past the burst
    /// threshold or a High/Realtime lane (`class >= 2`) is waiting while the
    /// primary workers are occupied. Declining due to low load must not mark
    /// staging as starved or count a refusal.
    fn start_for(&mut self, burst: bool, work: &Condvar) -> Option<Job> {
        if burst && !self.burst_needed() {
            return None;
        }
        let job = self.start_read(burst)?;
        if !burst {
            self.busy_primaries += 1;
            // A helper can wake on submit, see an idle primary, and sleep
            // again. Taking the last primary changes that predicate too.
            if self.busy_primaries == self.primary_workers && self.burst_needed() {
                work.notify_all();
            }
        }
        Some(job)
    }

    fn burst_needed(&self) -> bool {
        let Some(threshold) = self.burst_threshold else { return false };
        let busy = self.busy_primaries >= self.primary_workers;
        let mut waiting = 0;
        self.lanes.values().any(|lane| {
            waiting += lane.reads.len();
            waiting >= threshold || (busy && lane.class >= 2 && !lane.reads.is_empty())
        })
    }

    #[cfg(test)]
    fn start(&mut self) -> Option<Job> {
        self.start_for(false, &Condvar::new())
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    fn start_read(&mut self, burst: bool) -> Option<Job> {
        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let key = |l: &Lane, seq: u64| (clock[l.class], l.class, l.clock, seq);
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        // A full worker probe must never transfer one request's wait to a
        // different lane. Serve fronts at the bypass bound first, breaking
        // ties by the same weighted order as ordinary work.
        let ((can_bypass, _), winner, bytes) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, ..) = l.reads.front()?;
                let order = (l.bypasses < MAX_HOL_BYPASS, key(l, *seq));
                Some((order, id, staging_bytes(req)))
            })
            .min_by_key(|&(k, ..)| k)?;

        let id = if fits(bytes) {
            winner
        } else {
            let next = if can_bypass {
                self.lanes
                    .iter()
                    .filter_map(|(&id, l)| {
                        let (seq, req, ..) = l.reads.front()?;
                        fits(staging_bytes(req)).then_some((key(l, *seq), id))
                    })
                    .min_by_key(|&(k, _)| k)
            } else {
                None
            };
            let Some((admitted, id)) = next else {
                if !can_bypass {
                    stats::capped_probe();
                }
                self.starved = true;
                stats::refused();
                return None;
            };

            // Every earlier front was skipped for lack of space. Count only
            // actual starts, never failed probes or a priority change.
            for lane in self.lanes.values_mut() {
                if let Some((seq, ..)) = lane.reads.front()
                    && key(lane, *seq) < admitted
                {
                    lane.bypasses += 1;
                    stats::bypassed(lane.bypasses);
                }
            }
            id
        };
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request, queued, into) = lane.reads.pop_front()?;
        if lane.bypasses >= MAX_HOL_BYPASS {
            stats::capped_start();
        }
        lane.bypasses = 0;
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            seq,
            burst,
            request,
            into,
            staging,
            queued,
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        if !job.burst {
            self.busy_primaries -= 1;
        }
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers (on the title's
    /// Submit, or because the queue fills).
    fn submit(&mut self, id: u64) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let now = Stamp::now();
        // Reuse the lane's allocation across batches (larpcity/larp #1984).
        for command in lane.unsubmitted.drain(..) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => lane.reads.push_back((seq, request, now, into)),
                Command::Status(mut status) => {
                    status.submitted = now;
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        lane.flush();
        stats::depth(self.lanes.values().map(|l| l.reads.len()).sum());
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            // 4 priority classes: -1=Low(0), 0=Normal(1), 1=High(2), 2=Realtime(3) (larpcity #4014).
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            bypasses: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first_key_value().map(|r| *r.0)).any(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
            stats::status_written(status.submitted);
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Plain file reads also use a bounce
/// buffer to avoid kernel writes into guarded pages (larpcity/larp #339).
/// Memory sources borrow their bytes directly.
fn staging_bytes(request: &Request) -> u64 {
    if request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Notifies `larp_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released. Must be called
/// without holding the scheduler lock.
fn drop_unrun(command: Command) {
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    scheduler.close_lane(id);
}

impl Scheduler {
    fn close_lane(&self, id: u64) {
        let mut dropped = Vec::new();
        let mut dropped_requests = Vec::new();
        let mut lanes = self.lock();
        let Some(lane) = lanes.lanes.get_mut(&id) else {
            return;
        };
        lane.closed = true;
        for command in lane.unsubmitted.drain(..) {
            if let Command::Read(r, into) = command {
                dropped_requests.push(r);
                if let Some(into) = into {
                    dropped.push(into);
                }
            }
        }
        let had_reads = !lane.reads.is_empty();
        for (_, r, _, into) in lane.reads.drain(..) {
            dropped_requests.push(r);
            if let Some(into) = into {
                dropped.push(into);
            }
        }
        lane.statuses.clear(); // releases their arrays
        if had_reads {
            // A removed front may have been holding back other lanes. Wake
            // them before waiting for this lane's own outstanding reads.
            self.wake_staging(&mut lanes);
        }
        while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
            lanes.finished_waiters += 1;
            lanes = self
                .finished
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
            lanes.finished_waiters -= 1;
        }
        lanes.lanes.remove(&id);
        if lanes.finished_waiters > 0 {
            self.finished.notify_all();
        }
        drop(lanes);
        drop(dropped_requests);
        for into in dropped {
            larp_gpu::mips::landed(into, false);
        }
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }

    /// Our file object for a file-backed request (`None` for memory sources,
    /// unsupported options that never dereference `source`, or null; larp #5461).
    fn file_source(&self) -> Option<*mut Instance<File>> {
        (self.options & !(ZLIB | BCPACK) == 0 && !self.source.is_null())
            .then(|| self.source.cast_mut().cast())
    }
}

/// A queued read request, holding a reference on its file source (if any) so
/// releasing an `IDStorageFile` after enqueueing cannot free it while the
/// request is still queued or running (larp #5461).
struct QueuedRequest {
    request: Request,
}

impl QueuedRequest {
    fn new(request: Request) -> Self {
        if let Some(file) = request.file_source() {
            add_ref_instance(file);
        }
        Self { request }
    }

    /// Releases the held file reference early (outside the scheduler lock and
    /// before status completion is published).
    fn release_file(&mut self) {
        if let Some(file) = self.request.file_source() {
            self.request.source = std::ptr::null();
            release(file);
        }
    }
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        self.release_file();
    }
}

impl std::ops::Deref for QueuedRequest {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    let Some(scheduler) = scheduler() else {
        return false;
    };
    let end = at.saturating_add(len.max(1));
    let meets = |d: Option<(usize, usize)>| d.is_some_and(|(a, n)| a < end && at < a.saturating_add(n.max(1)));
    let lanes = scheduler.lock();
    lanes.lanes.values().any(|l| {
        l.unsubmitted.iter().any(|c| matches!(c, Command::Read(r, _) if meets(r.address_destination())))
            || l.reads.iter().any(|r| meets(r.1.address_destination()))
            || l.running.values().any(|&d| meets(d))
    })
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            drop(lanes);
            drop_unrun(command);
            return; // closed: dropped (a status releases its array; mip reads land failed)
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        // Full with commands the title has not submitted: nothing would
        // ever make room. They go now.
        if !lane.unsubmitted.is_empty() {
            lanes.submit(id);
            scheduler.work.notify_all();
            continue;
        }
        lanes.finished_waiters += 1;
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
        lanes.finished_waiters -= 1;
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        drop(lanes);
        drop_unrun(command);
        return;
    };
    lane.unsubmitted.push(command);
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::trace!(commands = pending, "dstorage: submit");
    lanes.submit(id);
    // Workers recheck the lane predicate under this lock. Release it first
    // so a woken worker can start a read without contending with Submit.
    drop(lanes);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\', ':']).next().unwrap_or_default()
}

/// Says why a request failed; its result.
#[cold]
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    fail_with_read(request, hr, why, None)
}

#[cold]
fn fail_with_read(request: &Request, hr: HRESULT, why: &str, read: Option<usize>) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        archive = request
            .file_source()
            .and_then(|_| file_id(request))
            .and_then(store::FileId::basename),
        offset = request.offset,
        source_size = request.source_size,
        read,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = basename(&text(request.name)),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
fn execute(request: &Request, into: Option<&Destination>) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = basename(&text(request.name)),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if matches!(into, None | Some(Destination::Refused)) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        let bytes = if options & MEMORY_SOURCE == 0 {
            Some(read_file_bytes(request)?)
        } else {
            None
        };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes {
                    out.copy_from_slice(data);
                    return Ok(size);
                }
                read_into(request, out).map(|()| size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    if let Some(result) = inflate_cache::serve(request) {
        let entry = result?;
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                let n = entry.fill(request, out)?;
                crate::exitgame::patch_inflated(&mut out[..n]);
                Ok(n)
            })
        })?;
        return Ok(Served::Decoded);
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // The store: a BCPack request from a file it holds is written from
    // there, through the same destination path as a decode.
    let wanted = store::wanted(request, file_id(request));
    let stored = wanted.as_ref().and_then(|w| stats::timed(Phase::Store, || w.get()));
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = vec![0; size];
            let n = unpacked_source(request, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        let n = bytes.len().min(size);
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })
        })?;
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, bc)?;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = unpack(request, bc, tables, &source, out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
            }
            if bc == 0 {
                crate::exitgame::patch_inflated(&mut out[..n]);
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

enum SourceBytes<'a> {
    Memory(&'a [u8]),
    Buffered(Scratch),
}

impl std::ops::Deref for SourceBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Memory(bytes) => bytes,
            Self::Buffered(buf) => buf,
        }
    }
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(request: &Request, bc: u8) -> Result<SourceBytes<'_>, HRESULT> {
    let source = read_source(request)?;
    if bc != 0 && request.options & ZLIB != 0 {
        let mut packed = Scratch::intermediate(request.intermediate_size as usize)
            .map_err(|_| fail(request, E_OUTOFMEMORY, "allocating zlib intermediate"))?;
        let n = inflate(&source, &mut packed)
            .map_err(|hr| fail_with_read(request, hr, "zlib before BCPack", Some(source.len())))?;
        packed.truncate(n);
        return Ok(SourceBytes::Buffered(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || bcpack::decode(bc, source, out, tables))
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => inflate(source, out).or_else(|hr| {
            // A failed recovery must not replace the original decoder HRESULT.
            inflate_cache::recover(request, source, out)
                .map_err(|why| fail_with_read(request, hr, &format!("zlib ({why})"), Some(source.len())))
        }),
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

/// Whether `libdeflate` is used for whole-buffer zlib decompression (default ON;
/// set `LARP_INFLATE=zlib` to fall back to `zlib-rs`).
fn use_libdeflate() -> bool {
    static USE: OnceLock<bool> = OnceLock::new();
    *USE.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_INFLATE").as_deref().map(str::trim),
            Ok("zlib") | Ok("zlib-rs") | Ok("0")
        );
        if on {
            tracing::info!("dstorage: zlib streams inflated with libdeflate 1.27 (set LARP_INFLATE=zlib for zlib-rs)");
        }
        on
    })
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    if use_libdeflate() {
        return inflate_libdeflate(source, out);
    }
    inflate_zlib(source, out).map_err(|_| INVALID_DATA)
}

fn inflate_libdeflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static DECOMP: std::cell::RefCell<Option<larp_deflate::Decompressor>> =
            std::cell::RefCell::new(larp_deflate::Decompressor::new());
    }
    DECOMP.with_borrow_mut(|slot| {
        let Some(d) = slot.as_mut() else {
            return inflate_zlib(source, out).map_err(|_| INVALID_DATA);
        };
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        match d.zlib(source, dest) {
            Ok(written) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: libdeflate zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, &'static str> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(state.error_message().unwrap_or(match other {
                    Ok(zlib_rs::Status::BufError) => "incomplete stream or insufficient output space",
                    Ok(zlib_rs::Status::StreamEnd) => "output exceeds destination",
                    Err(error) => error.as_str(),
                    _ => "zlib stream did not end",
                }))
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Reads `request.source`'s file for `source_size` bytes at `offset`.
///
/// The range is checked against the file's length first: a request past the
/// end fails with [`END_OF_FILE`] instead of allocating the size it asked for
/// (a title ask can be `u32::MAX`, 4 GiB) on the way to failing.
fn read_file_bytes(request: &Request) -> Result<Scratch, HRESULT> {
    let size = request.source_size as usize;
    if size == 0 {
        return Scratch::read(0).map_err(|_| E_OUTOFMEMORY);
    }
    // SAFETY: a file object we created; the title keeps it open.
    let state = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let file_len = match state.length {
        Some(len) => len,
        None => state
            .file
            .metadata()
            .map_err(|error| fail_with_read(request, from_win32(&error), "querying file length", Some(0)))?
            .len(),
    };
    if request
        .offset
        .checked_add(u64::from(request.source_size))
        .is_none_or(|end| end > file_len)
    {
        return Err(fail_with_read(request, END_OF_FILE, "source range past EOF", Some(0)));
    }
    let mut bytes = Scratch::read(size)
        .map_err(|_| fail_with_read(request, E_OUTOFMEMORY, "allocating source", Some(0)))?;
    read_into(request, &mut bytes)?;
    Ok(bytes)
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<SourceBytes<'_>, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(SourceBytes::Memory(bytes));
    }
    Ok(SourceBytes::Buffered(read_file_bytes(request)?))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, out))
}

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let entry = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let owned = entry.reader();
    let file = owned.as_ref().unwrap_or(&entry.file);
    let result = read_exact_at(file, out, request.offset);
    if let Some(reader) = owned {
        entry.readers.lock().unwrap_or_else(|e| e.into_inner()).push(reader);
    }
    result.map_err(|(done, hr)| fail_with_read(request, hr, "reading the source", Some(done)))
}

/// The range has already been checked against the file length. Report the
/// actual prefix read on error, never the size of the allocated buffer.
#[inline]
fn read_exact_at(file: &std::fs::File, out: &mut [u8], offset: u64) -> Result<(), (usize, HRESULT)> {
    let mut done = 0;
    while done < out.len() {
        match file.seek_read(&mut out[done..], offset + done as u64) {
            Ok(0) => return Err((done, END_OF_FILE)),
            Ok(n) => done += n,
            Err(error) => return Err((done, from_win32(&error))),
        }
    }
    Ok(())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let whole = request.destination_size as usize;
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), whole) };
            let written = fill(&mut out[..len])?;
            // Every byte of the destination is written: those the request
            // does not bring are zeros. The buffer's bytes are not zeroed
            // when it is made (`larp_gpu::mips`, a pooled buffer holds an
            // earlier read's), and its detiling reads every byte.
            zero_rest(out, written);
            return Ok(());
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    larp_gpu::kernel_wrote(request.destination as usize, len);
    #[cfg(test)]
    inflate_cache::tests::NOTIFIED.set(Some((request.destination as usize, len)));
    done.map(drop)
}

/// Zeroes `out` from `written` on (nothing when the bytes written fill it).
fn zero_rest(out: &mut [u8], written: usize) {
    if let Some(rest) = out.get_mut(written..) {
        rest.fill(0);
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests {
    use super::*;

    #[test]
    fn worker_priority_defaults_to_normal() {
        for asked in [None, Some("normal"), Some("0"), Some("off"), Some(""), Some("unknown")] {
            assert_eq!(worker_priority(asked, || panic!("no opt-in")), 0);
        }
    }

    #[test]
    fn worker_priority_opt_in_matches_translators_with_a_normal_floor() {
        for asked in ["match", "above", "1", "on", " MATCH ", "Above"] {
            for translators in [-1, 0, 1] {
                assert_eq!(worker_priority(Some(asked), || translators), translators.max(0));
            }
        }
    }

    /// A mip buffer's destination is written whole: what the request does
    /// not bring is zeros, whatever the buffer held before.
    #[test]
    fn the_rest_of_a_buffer_destination_is_zeroed() {
        let mut out = [0xA5u8; 16];
        zero_rest(&mut out, 10);
        assert_eq!(out[..10], [0xA5; 10]);
        assert_eq!(out[10..], [0; 6]);
        let mut full = [0xA5u8; 4];
        zero_rest(&mut full, 4);
        assert_eq!(full, [0xA5; 4]);
        zero_rest(&mut full, 9);
        assert_eq!(full, [0xA5; 4]);
    }

    #[test]
    fn dstorage_workers_are_capped_by_installed_memory() {
        assert_eq!(streaming_workers(12, 12, 0), 2);
        assert_eq!(streaming_workers(4, 8, 0), 2);
        assert_eq!(streaming_workers(1, 1, 0), 1);
        assert_eq!(streaming_workers(2, 2, 0), 2);
        assert_eq!(streaming_workers(12, 12, 6), 6);
        assert_eq!(streaming_workers(12, 16, 0), 12);
        assert_eq!(dstorage_workers_for(Some(15), 16), 4);
        assert_eq!(dstorage_workers_for(Some(16), 16), 4);
        assert_eq!(dstorage_workers_for(Some(17), 16), 6);
        assert_eq!(dstorage_workers_for(Some(23), 16), 6);
        assert_eq!(dstorage_workers_for(Some(24), 16), 6);
        assert_eq!(dstorage_workers_for(Some(25), 16), 8);
        assert_eq!(dstorage_workers_for(Some(31), 24), 8);
        assert_eq!(dstorage_workers_for(Some(32), 16), 8);
        assert_eq!(dstorage_workers_for(Some(63), 32), 8);
        assert_eq!(dstorage_workers_for(Some(128), 32), 8);
        assert_eq!(dstorage_workers_for(None, 12), 8);
        assert_eq!(dstorage_workers_for(Some(32), 8), 4);
        assert_eq!(dstorage_workers_for(Some(32), 4), 4);
        assert_eq!(dstorage_workers_for(Some(16), 0), 1);

        assert_eq!(staging_floor(Some(8)), 32 << 20);
        assert_eq!(staging_floor(Some(15)), 64 << 20);
        assert_eq!(staging_floor(Some(31)), 128 << 20);
    }

    fn test_lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; 4],
            now: 0,
            lane_now: [0; 4],
            primary_workers: 2,
            busy_primaries: 0,
            burst_threshold: Some(4),
            finished_waiters: 0,
        }
    }

    #[test]
    fn failed_primary_spawns_leave_a_worker_for_small_queues_or_fail_startup() {
        assert_eq!(spawn_workers(2, 2, |_, _| false), None);
        let mut roles = Vec::new();
        let counts = spawn_workers(2, 2, |i, burst| {
            if i == 3 {
                roles.push(burst);
                true
            } else {
                false
            }
        });
        assert_eq!(counts, Some((1, 0)));
        assert_eq!(roles, [false]);
        let mut lanes = test_lanes(STAGING);
        lanes.lanes.insert(1, Lane::new(0, 8));
        push_read(&mut lanes, 1, 4096);
        let job = lanes.start_for(roles[0], &Condvar::new()).expect("one ordinary read must run");
        lanes.finish(&job, Ok(()));

        roles.clear();
        let counts = spawn_workers(2, 2, |i, burst| {
            roles.push(burst);
            i != 0
        });
        assert_eq!(counts, Some((2, 1)));
        assert_eq!(roles, [false, false, false, true]);
    }

    #[test]
    fn last_busy_primary_wakes_sleeping_helper_for_third_urgent_read() {
        use std::time::{Duration, Instant};
        const LIMIT: Duration = Duration::from_secs(5);
        let mut lanes = test_lanes(STAGING);
        lanes.lanes.insert(1, Lane::new(1, 8));
        for _ in 0..3 {
            push_read(&mut lanes, 1, 4096);
        }
        let scheduler = Scheduler {
            lanes: Mutex::new(lanes),
            work: Condvar::new(),
            finished: Condvar::new(),
        };
        std::thread::scope(|scope| {
            let (ready, waiting) = std::sync::mpsc::channel();
            let s = &scheduler;
            let helper = scope.spawn(move || {
                let mut lanes = s.lock();
                assert!(lanes.start_for(true, &s.work).is_none());
                // The primaries cannot acquire the lock until the helper waits.
                ready.send(()).unwrap();
                let deadline = Instant::now() + LIMIT;
                loop {
                    let left = deadline.saturating_duration_since(Instant::now());
                    let (guard, timeout) = s.work.wait_timeout(lanes, left).unwrap();
                    lanes = guard;
                    assert!(!timeout.timed_out() && Instant::now() < deadline, "helper stayed asleep");
                    if let Some(job) = lanes.start_for(true, &s.work) {
                        lanes.finish(&job, Ok(()));
                        return job.seq;
                    }
                }
            });
            waiting.recv_timeout(LIMIT).unwrap();
            let mut lanes = scheduler.lock();
            let first = lanes.start_for(false, &scheduler.work).unwrap();
            assert!(!lanes.burst_needed());
            let second = lanes.start_for(false, &scheduler.work).unwrap();
            drop(lanes);
            assert_eq!(helper.join().unwrap(), 2);
            let mut lanes = scheduler.lock();
            assert_eq!(lanes.busy_primaries, 2);
            lanes.finish(&first, Ok(()));
            lanes.finish(&second, Ok(()));
            assert_eq!(lanes.busy_primaries, 0);
        });
    }

    #[test]
    fn burst_workers_stay_idle_on_light_load_and_wake_on_backlog_or_urgent_lanes() {
        assert_eq!(burst_workers_for(4, 2, 0), 2);
        assert_eq!(burst_workers_for(12, 2, 0), 2);
        assert_eq!(burst_workers_for(12, 12, 0), 0);
        assert_eq!(burst_workers_for(12, 4, 4), 0);

        let mut lanes = test_lanes(STAGING);
        lanes.lanes.insert(1, Lane::new(0, 16)); // Normal
        lanes.lanes.insert(2, Lane::new(1, 16)); // High

        // Light normal backlog (< burst_threshold=4): burst worker stays idle
        // without marking staging as starved.
        for _ in 0..3 {
            push_read(&mut lanes, 1, 1 << 20);
        }
        assert!(lanes.start_for(true, &Condvar::new()).is_none());
        assert!(!lanes.starved);

        // Once backlog hits threshold (4 queued), burst worker assists.
        push_read(&mut lanes, 1, 1 << 20);
        let assisted = lanes.start_for(true, &Condvar::new()).expect("burst wakes on backlog");
        assert_eq!(assisted.lane, 1);
        lanes.finish(&assisted, Ok(()));
        // Drain remaining 3 normal reads back to 0.
        for _ in 0..3 {
            let job = lanes.start().unwrap();
            lanes.finish(&job, Ok(()));
        }

        // Two primary workers busy on normal reads + 1 High-priority read waiting:
        // burst worker wakes immediately so urgent work is not starved behind
        // slow normal decodes.
        push_read(&mut lanes, 1, 2 << 20);
        push_read(&mut lanes, 1, 2 << 20);
        let p1 = lanes.start().unwrap();
        let p2 = lanes.start().unwrap();
        push_read(&mut lanes, 2, 1 << 20);
        let urgent = lanes.start_for(true, &Condvar::new()).expect("burst wakes for urgent lane");
        assert_eq!(urgent.lane, 2);
        lanes.finish(&urgent, Ok(()));
        lanes.finish(&p1, Ok(()));
        lanes.finish(&p2, Ok(()));
    }

    fn test_req(source_size: u32, options: u64) -> Request {
        Request {
            options,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            destination_size: source_size,
            source: std::ptr::null(),
            offset: 0,
            source_size,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn push_read(lanes: &mut Lanes, id: u64, source_size: u32) {
        lanes
            .lanes
            .get_mut(&id)
            .unwrap()
            .unsubmitted
            .push(Command::Read(QueuedRequest::new(test_req(source_size, ZLIB)), None));
        lanes.submit(id);
    }

    #[test]
    fn plain_file_reads_share_staging_and_release_it_even_on_failure() {
        let mut lanes = test_lanes(8 << 20);
        lanes.lanes.insert(1, Lane::new(0, 8));
        let lane = lanes.lanes.get_mut(&1).unwrap();
        for options in [0, 0, ZLIB] {
            lane.unsubmitted.push(Command::Read(
                QueuedRequest::new(test_req(6 << 20, options)),
                None,
            ));
        }
        lanes.submit(1);

        let first = lanes.start().unwrap();
        assert_eq!(lanes.staged, 6 << 20);
        assert!(lanes.start().is_none());
        lanes.finish(&first, Err(END_OF_FILE));
        let mut second = lanes.start().unwrap();
        assert_eq!(second.seq, 1);
        assert!(lanes.start().is_none());
        lanes.release_staging(&mut second);
        let compressed = lanes.start().unwrap();
        assert_eq!(compressed.staging, 6 << 20);
        lanes.finish(&second, Ok(()));
        lanes.finish(&compressed, Ok(()));
        assert_eq!(lanes.staged, 0);
        assert_eq!(staging_bytes(&test_req(6 << 20, MEMORY_SOURCE)), 0);
        assert_eq!(staging_bytes(&test_req(6 << 20, MEMORY_SOURCE | ZLIB)), 0);
    }

    #[test]
    fn submit_reuses_the_lane_allocation_without_reordering_reads() {
        let mut lanes = test_lanes(STAGING);
        lanes.lanes.insert(1, Lane::new(0, 8));
        let mut allocation = None;
        for batch in 0..2 {
            let lane = lanes.lanes.get_mut(&1).unwrap();
            for tag in (batch * 3)..(batch * 3 + 3) {
                let request = Request { tag, ..test_req(1, 0) };
                lane.unsubmitted.push(Command::Read(QueuedRequest::new(request), None));
            }
            let before = (lane.unsubmitted.as_ptr(), lane.unsubmitted.capacity());
            assert_eq!(*allocation.get_or_insert(before), before);
            lanes.submit(1);
            let commands = &lanes.lanes[&1].unsubmitted;
            assert!(commands.is_empty());
            assert_eq!((commands.as_ptr(), commands.capacity()), before);
        }
        for seq in 0..6 {
            let job = lanes.start().unwrap();
            assert_eq!((job.seq, job.request.tag), (seq, seq));
            lanes.finish(&job, Ok(()));
        }
    }

    #[test]
    fn start_bypasses_head_of_line_blocking_across_lanes_and_allows_first_large_request() {
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 8));
        lanes.lanes.insert(2, Lane::new(0, 8));

        // First large request (> staging) is still allowed when staged == 0.
        push_read(&mut lanes, 1, 20 << 20);
        let mut large = lanes.start().expect("first large request allowed");
        assert_eq!(large.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.release_staging(&mut large);
        assert_eq!(lanes.staged, 0);
        assert_eq!(large.staging, 0);
        lanes.finish(&large, Ok(()));
        assert_eq!(lanes.staged, 0);

        // Hold 10 MiB in flight; high-priority lane 1 wants 12 MiB (doesn't fit),
        // normal-priority lane 2 wants 4 MiB (fits) -> lane 2 starts instead of HoL blocking.
        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB request fits");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 4 << 20);

        let small = lanes.start().expect("smaller lane 2 request bypasses HoL");
        assert_eq!(small.lane, 2);
        assert_eq!(lanes.staged, 14 << 20);
        assert!(!lanes.starved);

        // Now only lane 1's 12 MiB remains and doesn't fit -> starved.
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        lanes.finish(&small, Ok(()));
        assert_eq!(lanes.staged, 0);
        let now_fits = lanes.start().expect("lane 1 fits once staging freed");
        assert_eq!(now_fits.lane, 1);
        lanes.finish(&now_fits, Ok(()));
    }

    #[test]
    fn start_prevents_hol_starvation_under_sustained_small_requests() {
        // 1. Sustained stream of small requests while a holding job keeps staging > 0.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        assert_eq!(lanes.staged, 10 << 20);

        push_read(&mut lanes, 1, 12 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        let mut bypasses = 0usize;
        for _ in 0..(MAX_HOL_BYPASS + 4) {
            if let Some(job) = lanes.start() {
                assert_eq!(job.lane, 2, "only small fitting requests may bypass hold");
                bypasses += 1;
                lanes.finish(&job, Ok(()));
                push_read(&mut lanes, 2, 2 << 20);
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(bypasses, MAX_HOL_BYPASS);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("blocked large winner starts immediately after drain");
        assert_eq!(large.lane, 1);
        assert_eq!(large.staging, 12 << 20);
        lanes.finish(&large, Ok(()));

        // 2. Partial drain where hold finishes while a 6 MiB bypass stays in flight:
        //    subsequent 6 MiB requests cannot keep staged >= 6 MiB forever.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 8 << 20);
        let hold = lanes.start().expect("8 MiB hold starts");
        push_read(&mut lanes, 1, 12 << 20);
        push_read(&mut lanes, 2, 6 << 20);
        push_read(&mut lanes, 2, 6 << 20);

        let mut in_flight = lanes.start().expect("first 6 MiB bypasses hold");
        assert_eq!(in_flight.lane, 2);
        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 6 << 20);

        let mut total_bypasses = 1usize;
        for _ in 0..MAX_HOL_BYPASS {
            push_read(&mut lanes, 2, 6 << 20);
            if let Some(next) = lanes.start() {
                assert_eq!(next.lane, 2);
                total_bypasses += 1;
                lanes.finish(&in_flight, Ok(()));
                in_flight = next;
            } else {
                assert!(lanes.starved);
                break;
            }
        }
        assert_eq!(total_bypasses, MAX_HOL_BYPASS);
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&in_flight, Ok(()));
        assert_eq!(lanes.staged, 0);
        let large = lanes
            .start()
            .expect("12 MiB winner starts once remaining bypass drains");
        assert_eq!(large.lane, 1);
        lanes.finish(&large, Ok(()));

        // 3. Oversized winner (> staging) still starts at staged == 0 even with small stream.
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(1, 32));
        lanes.lanes.insert(2, Lane::new(0, 64));

        push_read(&mut lanes, 2, 10 << 20);
        let hold = lanes.start().expect("10 MiB hold starts");
        push_read(&mut lanes, 1, 20 << 20);
        for _ in 0..8 {
            push_read(&mut lanes, 2, 2 << 20);
        }

        for _ in 0..MAX_HOL_BYPASS {
            let job = lanes.start().expect("bypass within budget");
            assert_eq!(job.lane, 2);
            lanes.finish(&job, Ok(()));
            push_read(&mut lanes, 2, 2 << 20);
        }
        assert!(lanes.start().is_none());
        assert!(lanes.starved);

        lanes.finish(&hold, Ok(()));
        assert_eq!(lanes.staged, 0);
        let oversized = lanes
            .start()
            .expect("oversized request starts when staged == 0");
        assert_eq!(oversized.lane, 1);
        assert_eq!(lanes.staged, 20 << 20);
        lanes.finish(&oversized, Ok(()));

        let resumed = lanes
            .start()
            .expect("small stream resumes once oversized finishes");
        assert_eq!(resumed.lane, 2);
        lanes.finish(&resumed, Ok(()));
    }

    #[test]
    fn start_bounds_high_lane_wait_with_full_probe() {
        check_high_lane_wait(true);
    }

    #[test]
    fn start_bounds_high_lane_wait_without_full_probe() {
        check_high_lane_wait(false);
    }

    fn check_high_lane_wait(probe_full: bool) {
        const NORMAL: u64 = 1;
        const HIGH_A: u64 = 2;
        const HIGH_B: u64 = 3;
        let mut lanes = test_lanes(10 << 20);
        lanes.lanes.insert(NORMAL, Lane::new(0, 32));
        lanes.lanes.insert(HIGH_A, Lane::new(1, 32));
        lanes.lanes.insert(HIGH_B, Lane::new(1, 32));

        // Keep both streams queued past the bound so exhaustion cannot rescue A.
        for _ in 0..MAX_HOL_BYPASS + 2 {
            push_read(&mut lanes, NORMAL, 6 << 20);
        }
        push_read(&mut lanes, HIGH_A, 6 << 20);
        let array: Array = Instance::create(
            Object::new("dstorage status array", &STATUS_VTABLE),
            StatusArray { entries: Box::new([AtomicI32::new(E_PENDING)]) },
        )
        .cast();
        let status = || Status { array, index: 0, submitted: Stamp::now() };
        // The observer and queued status each own a reference, including on panic.
        let observer = status();
        add_ref_instance(array);
        lanes.lanes.get_mut(&HIGH_A).unwrap().unsubmitted.push(Command::Status(status()));
        lanes.submit(HIGH_A);
        let lane = lanes.lanes.get_mut(&HIGH_B).unwrap();
        for _ in 0..MAX_HOL_BYPASS + 2 {
            let request = Request { destination_size: 60 << 20, ..test_req(4 << 20, ZLIB) };
            lane.unsubmitted.push(Command::Read(QueuedRequest::new(request), None));
        }
        lanes.submit(HIGH_B);

        let mut normal = lanes.start().expect("normal wins the initial class tie");
        assert_eq!(normal.lane, NORMAL);
        for _ in 0..=MAX_HOL_BYPASS {
            // Only B fits beside normal. Its 60 MiB output costs as much at high
            // priority as 6 MiB at normal priority, restoring the class tie.
            let bypass = lanes.start();
            if let Some(b) = &bypass {
                assert_eq!(b.lane, HIGH_B);
                assert_eq!(lanes.staged, lanes.staging);
                if probe_full {
                    // A third worker finding no space must not erase A's wait.
                    assert!(lanes.start().is_none());
                }
            }

            lanes.finish(&normal, Ok(()));
            // Give the finishing worker a turn before B releases its 4 MiB.
            let mut next = lanes.start();
            if let Some(b) = bypass {
                lanes.finish(&b, Ok(()));
                if next.is_none() {
                    next = lanes.start();
                }
            }
            let job = next.expect("a read must start after staging drains");
            assert_eq!(status_result(observer.array, 0), E_PENDING);
            if job.lane == HIGH_A {
                lanes.finish(&job, Ok(()));
                assert_eq!(status_result(observer.array, 0), S_OK);
                return;
            }
            assert_eq!(job.lane, NORMAL);
            normal = job;
        }
        panic!("high A never started within the bypass bound (probe_full={probe_full})");
    }

    #[test]
    fn two_workers_cannot_starve_a_normal_read_across_staging_drains() {
        const HIGH: u64 = 1;
        const A: u64 = 2;
        const B: u64 = 3;
        let mut lanes = test_lanes(STAGING);
        lanes.lanes.insert(HIGH, Lane::new(1, 8));
        lanes.lanes.insert(A, Lane::new(0, 8));
        lanes.lanes.insert(B, Lane::new(0, 8));
        push_read(&mut lanes, HIGH, 16 << 20);
        let mut high = lanes.start().unwrap();
        push_read(&mut lanes, A, 18 << 20);

        // In weighted MiB, (high, normal) goes from (160, 0) to (160, 200)
        // after B, then (360, 200) after the next high. Both clocks advance
        // by 200 per cycle, so A wins while blocked and loses on every drain.
        for _ in 0..(2 * MAX_HOL_BYPASS + 2) {
            push_read(&mut lanes, HIGH, 20 << 20);
            if lanes.lanes[&B].reads.is_empty() {
                push_read(&mut lanes, B, 2 << 20);
            }

            // Only B fits alongside high. Worker two may also wait for A.
            if let Some(small) = lanes.start() {
                assert_eq!(small.lane, B);
                lanes.finish(&small, Ok(()));
                // Worker two retries before worker one releases staging.
                assert!(lanes.start().is_none());
            }
            lanes.finish(&high, Ok(()));
            let next = lanes.start().expect("pending work after a full drain");
            if next.lane == A {
                lanes.finish(&next, Ok(()));
                return;
            }
            assert_eq!(next.lane, HIGH);
            high = next;
        }
        panic!("the 18 MiB normal read never started despite repeated full drains");
    }

    #[test]
    fn removing_one_blocked_front_preserves_the_other_fronts_turn() {
        let (first, second, small, high) = (1, 2, 3, 4);
        let mut lanes = test_lanes(10 << 20);
        for id in [first, second, small] {
            lanes.lanes.insert(id, Lane::new(0, 8));
        }
        lanes.lanes.insert(high, Lane::new(1, 8));
        push_read(&mut lanes, small, 6 << 20);
        let hold = lanes.start().unwrap();
        push_read(&mut lanes, first, 8 << 20);
        push_read(&mut lanes, second, 8 << 20);
        push_read(&mut lanes, second, 8 << 20);

        // Both zero-clock fronts precede small. Only actual starts age them.
        for _ in 0..MAX_HOL_BYPASS {
            for _ in 0..=MAX_HOL_BYPASS {
                assert!(lanes.start().is_none());
            }
            push_read(&mut lanes, small, 4 << 20);
            let job = lanes.start().expect("failed probes spent the bypass budget");
            assert_eq!(job.lane, small);
            lanes.finish(&job, Ok(()));
        }

        lanes.lanes.remove(&first).unwrap();
        push_read(&mut lanes, high, 1 << 20);
        assert!(lanes.clock[lanes.lanes[&high].class] < lanes.clock[lanes.lanes[&second].class]);
        assert!(
            lanes.start().is_none(),
            "second must keep its turn while staging drains"
        );
        lanes.finish(&hold, Ok(()));
        let aged = lanes.start().unwrap();
        assert_eq!(aged.lane, second);
        lanes.finish(&aged, Ok(()));

        // Both fit again. The next front must inherit no priority boost.
        for expected in [high, second] {
            let job = lanes.start().unwrap();
            assert_eq!(job.lane, expected);
            lanes.finish(&job, Ok(()));
        }
    }

    #[test]
    fn growing_staging_wakes_a_blocked_read_before_completion() {
        check_staging_wake(false);
    }

    #[test]
    fn closing_a_blocked_winner_wakes_other_lanes_before_close_returns() {
        check_staging_wake(true);
    }

    fn check_staging_wake(close: bool) {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        const LIMIT: Duration = Duration::from_secs(2);
        let mut lanes = test_lanes(16 << 20);
        lanes.lanes.insert(1, Lane::new(0, 8));
        if close {
            // Tie the lane clocks after the hold so the earlier 12 MiB read wins.
            lanes.lanes.insert(2, Lane::new(0, 8));
            push_read(&mut lanes, 2, 10 << 20);
            let warmup = lanes.start().unwrap();
            lanes.finish(&warmup, Ok(()));
        }
        push_read(&mut lanes, 1, 10 << 20);
        let hold = lanes.start().unwrap();
        push_read(&mut lanes, 1, 12 << 20);
        if close {
            for _ in 0..=MAX_HOL_BYPASS {
                push_read(&mut lanes, 2, 1 << 20);
            }
            for _ in 0..MAX_HOL_BYPASS {
                let small = lanes.start().unwrap();
                assert_eq!(small.lane, 2);
                lanes.finish(&small, Ok(()));
            }
            assert_eq!(lanes.lanes[&1].bypasses, MAX_HOL_BYPASS);
        }
        assert_eq!(lanes.staged, 10 << 20);
        let scheduler = Scheduler {
            lanes: Mutex::new(lanes),
            work: Condvar::new(),
            finished: Condvar::new(),
        };
        std::thread::scope(|scope| {
            let (ready, waiting) = mpsc::channel();
            let s = &scheduler;
            let worker = scope.spawn(move || {
                let mut lanes = s.lock();
                assert!(lanes.start().is_none());
                // The mutator cannot acquire lanes until wait atomically unlocks it.
                ready.send(()).unwrap();
                let deadline = Instant::now() + LIMIT;
                loop {
                    let left = deadline.saturating_duration_since(Instant::now());
                    let (guard, timeout) = s.work.wait_timeout(lanes, left).unwrap();
                    lanes = guard;
                    if timeout.timed_out() || Instant::now() >= deadline {
                        return None;
                    }
                    if let Some(job) = lanes.start() {
                        lanes.finish(&job, Ok(()));
                        return Some((job.lane, job.staging));
                    }
                }
            });
            waiting.recv_timeout(LIMIT).unwrap();
            let closer = if close {
                Some(scope.spawn(move || s.close_lane(1)))
            } else {
                s.set_staging(22 << 20);
                None
            };

            // Even on timeout or worker panic, let close finish before asserting.
            let progress = worker.join();
            let mut lanes = s.lock();
            let closing = lanes.lanes.get(&1).is_some_and(|lane| {
                lane.closed && lane.reads.is_empty() && lane.running.contains_key(&hold.seq)
            });
            lanes.finish(&hold, Ok(()));
            drop(lanes);
            s.finished.notify_all();
            if let Some(closer) = closer {
                closer.join().unwrap();
                assert!(closing);
                assert!(!s.lock().lanes.contains_key(&1));
            }
            let expected = if close { (2, 1 << 20) } else { (1, 12 << 20) };
            assert_eq!(progress.unwrap(), Some(expected), "no progress before hold finished");
        });
    }

    #[test]
    fn cold_bcpack_file_requests_match_gdk_and_reject_bad_lane_ends() {
        use std::io::Write;

        // Start with an unopened store and fresh process-wide BCPack tables.
        const CHILD: &str = "LARP_TEST_DSTORAGE_COLD_BCPACK";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        // Synthetic GDK vectors from @wish131400 (larpcity/larp#1855) via @SergeAx
        // (skuza-oss/vodka#470, GPL-3.0-or-later). See larp-formats/src/bcpack/tests.rs.
        const BC1: [u8; 72] = [
            0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
            0x03, 0x01, 0x01, 0x20, 0x40, 0x20, 0x20, 0x40, 0x20, 0x01, 0x01, 0x04, 0x10, 0x04, 0x04,
            0x10, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x05, 0x11, 0x05,
            0x05, 0x11, 0x05, 0x10, 0x10, 0x10, 0x10, 0x03, 0x03, 0x03, 0x03, 0x01, 0x01, 0x01, 0x01,
            0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02,
        ];
        const BC4: [u8; 72] = [
            0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
            0x03, 0x01, 0x01, 0x01, 0x01, 0x40, 0x40, 0x40, 0x40, 0x01, 0x01, 0x01, 0x01, 0x10, 0x10,
            0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x11,
            0x11, 0x11, 0x11, 0x10, 0x10, 0x10, 0x10, 0x03, 0x03, 0x03, 0x03, 0x40, 0x40, 0x40, 0x40,
            0x10, 0x10, 0x10, 0x10, 0x00, 0x00, 0x00, 0x00, 0x11, 0x11, 0x11, 0x11,
        ];

        struct Fixture(std::path::PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                let removed = std::fs::remove_file(&self.0);
                if !std::thread::panicking() {
                    removed.unwrap();
                }
            }
        }

        let run = |case: &str, bc: u64, packed: &[u8]| {
            let path = std::env::temp_dir().join(format!("larp-bcpack-{}-{case}.bin", std::process::id()));
            let mut writer = std::fs::File::create_new(&path).unwrap();
            let fixture = Fixture(path);
            let written = writer.write_all(packed);
            drop(writer);
            written.unwrap();

            let handle = std::fs::File::open(&fixture.0).unwrap();
            let id = store::FileId::of(&fixture.0.to_string_lossy(), &handle).unwrap();
            let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(handle, Some(id)));
            let mut out = [0xa5u8; 8];
            let request = QueuedRequest::new(Request {
                source: file.cast_const(),
                destination: out.as_mut_ptr().cast(),
                destination_size: out.len() as u32,
                ..test_req(packed.len() as u32, bc << 1)
            });
            release::<File>(file.cast()); // The queue owns the remaining reference.
            let result = execute(&request, Some(&Destination::Title));
            drop(request);
            (result, out)
        };

        let (result, out) = run("bc4", 4, &BC4);
        assert!(matches!(result, Ok(Served::Decoded)));
        assert_eq!(out, [0x80, 0x80, 0x49, 0x92, 0x24, 0x49, 0x92, 0x24]);
        let (result, out) = run("bc1", 1, &BC1);
        assert!(matches!(result, Ok(Served::Decoded)));
        assert_eq!(out, [0, 0, 0, 0, 0xaa, 0xaa, 0xaa, 0xaa]);

        // Request exactly the bytes on disk so truncation reaches the decoder.
        let mut damaged = BC4;
        *damaged.last_mut().unwrap() ^= 1;
        for (case, bytes) in [("truncated", &BC4[..BC4.len() - 1]), ("damaged", &damaged[..])] {
            let (result, out) = run(case, 4, bytes);
            assert_eq!(result.map(drop), Err(INVALID_DATA), "{case}");
            assert_eq!(out, [0xa5; 8], "{case}");
        }
    }

    #[test]
    fn a_short_file_read_cannot_publish_an_earlier_requests_bytes() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-short-{}.bin", std::process::id()));
        std::fs::write(&path, b"hello").unwrap();
        let mut state = File::new(std::fs::File::open(&path).unwrap(), None);
        // Simulate an unexpected short read after the original range check.
        state.length = Some(8);
        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
        let mut out = [0xa5u8; 8];
        let request = Request {
            destination: out.as_mut_ptr().cast(),
            source: file.cast_const(),
            ..test_req(8, 0)
        };
        Scratch::read(8).unwrap().fill(0xcc);
        assert!(matches!(execute(&request, Some(&Destination::Title)), Err(END_OF_FILE)));
        assert_eq!(out, [0xa5; 8]);
        let short = Request { source_size: 3, offset: 2, ..request };
        assert!(matches!(execute(&short, Some(&Destination::Title)), Ok(Served::Plain)));
        assert_eq!(&out, b"llo\xa5\xa5\xa5\xa5\xa5");
        release::<File>(file.cast());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn short_reread_counts_only_the_prefix_and_preserves_the_decode_error() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-retry-{}.rpf", std::process::id()));
        std::fs::write(&path, b"hello").unwrap();
        let handle = std::fs::File::open(&path).unwrap();
        let mut bytes = [0xa5; 4];
        assert_eq!(read_exact_at(&handle, &mut bytes, 2), Err((3, END_OF_FILE)));
        assert_eq!(&bytes, b"llo\xa5");
        let name = r"X:\private/folder\TEST.RPF";
        assert_eq!(basename(name), "TEST.RPF");
        let id = store::FileId::of(name, &handle).unwrap();
        assert_eq!(id.basename(), Some("test.rpf"));
        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(handle, Some(id)));
        let request = Request {
            source: file.cast_const(),
            offset: 2,
            destination_size: 65536,
            ..test_req(4, ZLIB)
        };
        let mut out = vec![0xa5; 65536];
        assert_eq!(unpack(&request, 0, None, b"bad!", &mut out), Err(INVALID_DATA));
        assert!(out.iter().all(|&b| b == 0xa5));
        release::<File>(file.cast());
        std::fs::remove_file(path).unwrap();
    }

    /// A file read whose range runs past the file's end fails with
    /// `END_OF_FILE` before the request's size is allocated.
    #[test]
    fn a_past_eof_file_read_fails_without_allocating_source_size() {
        let path = std::env::temp_dir().join(format!("larp-dstorage-eof-{}.bin", std::process::id()));
        std::fs::write(&path, b"hello").unwrap();
        let state = File::new(std::fs::File::open(&path).unwrap(), None);
        let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), state);
        let mut out = [0xa5u8; 4];
        let request = Request {
            destination: out.as_mut_ptr().cast(),
            source: file.cast_const(),
            offset: 2,
            ..test_req(u32::MAX, 0)
        };
        assert!(matches!(read_file_bytes(&request), Err(END_OF_FILE)));
        assert!(matches!(read_source(&request), Err(END_OF_FILE)));
        let overflow = Request {
            offset: u64::MAX,
            source_size: 4,
            destination_size: 4,
            ..request
        };
        assert!(matches!(execute(&overflow, Some(&Destination::Title)), Err(END_OF_FILE)));
        assert_eq!(out, [0xa5; 4]);
        let empty = Request { source_size: 0, ..overflow };
        assert!(read_file_bytes(&empty).unwrap().is_empty());
        // A range that fits is still read, and its bytes still come back.
        let in_range = Request { offset: 1, ..overflow };
        assert!(matches!(execute(&in_range, Some(&Destination::Title)), Ok(Served::Plain)));
        assert_eq!(&out, b"ello");
        release::<File>(file.cast());
        std::fs::remove_file(&path).unwrap();
    }
}
