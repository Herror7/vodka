//! Short-lived working set for ordinary zlib requests. Changing the camera can
//! repeatedly request the same compressed blocks, even when the file data is
//! already in the OS cache. BCPack uses the separate persistent store.
use super::{HRESULT, MEMORY_SOURCE, Request, Scratch, SourceBytes, ZLIB};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

const SHARDS: usize = 16;
const MIB: usize = 1 << 20;
const MAX_ENTRIES: usize = 4096;
const MAX_RECORD_BYTES: usize = 4 * MIB;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    File {
        generation: u64,
        offset: u64,
        bytes: u32,
    },
    Memory([u8; 32]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    source: Source,
    size: u32,
}

#[derive(Default)]
struct Shard {
    used: usize,
    order: VecDeque<Key>,
    data: HashMap<Key, (Arc<Vec<u8>>, bool)>,
}

impl Shard {
    fn get(&mut self, key: &Key) -> Option<Arc<Vec<u8>>> {
        let (value, used) = self.data.get_mut(key)?;
        *used = true;
        Some(value.clone())
    }

    // Second chance for frequently zoomed assets. A scan of unrelated world
    // data should evict cold entries first. One order entry per live key.
    fn insert(&mut self, key: Key, value: Arc<Vec<u8>>, budget: usize) {
        let cost = value.capacity();
        if cost > budget || self.data.contains_key(&key) {
            return;
        }
        while self.used + cost > budget || self.order.len() >= MAX_ENTRIES {
            let Some(old) = self.order.pop_front() else {
                return;
            };
            if let std::collections::hash_map::Entry::Occupied(mut entry) = self.data.entry(old) {
                if std::mem::take(&mut entry.get_mut().1) {
                    self.order.push_back(old);
                } else {
                    self.used -= entry.remove().0.capacity();
                }
            }
        }
        self.order.push_back(key);
        self.used += cost;
        self.data.insert(key, (value, false));
    }
}

fn budget_mb(ram: Option<u64>) -> usize {
    match ram {
        Some(48..) => 768,
        Some(24..) => 512,
        Some(15..) => 192,
        _ => 0,
    }
}

fn budget() -> usize {
    #[cfg(test)]
    if let Some(limit) = tests::LIMIT.get() {
        return limit;
    }
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        let mb = std::env::var("LARP_INFLATE_CACHE_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| budget_mb(super::total_ram_gib()))
            .min(2048);
        tracing::info!(mb, "dstorage: decoded zlib working set");
        mb * MIB / SHARDS
    })
}

fn shard(key: &Key) -> &'static Mutex<Shard> {
    static CACHE: OnceLock<[Mutex<Shard>; SHARDS]> = OnceLock::new();
    let shards = CACHE.get_or_init(|| std::array::from_fn(|_| Mutex::default()));
    let seed = match key.source {
        Source::File {
            generation, offset, ..
        } => offset ^ generation.wrapping_mul(0x9e3779b97f4a7c15),
        Source::Memory(bytes) => u64::from_le_bytes(bytes[..8].try_into().unwrap()),
    };
    &shards[(seed.wrapping_mul(0x9e3779b97f4a7c15) >> 60) as usize]
}

fn count(hit: bool, size: usize, memory: bool) {
    static REPORT: OnceLock<bool> = OnceLock::new();
    if !*REPORT.get_or_init(|| std::env::var("LARP_INFLATE_STATS").as_deref() == Ok("1")) {
        return;
    }
    static REQUESTS: AtomicU64 = AtomicU64::new(0);
    static MEMORY: AtomicU64 = AtomicU64::new(0);
    static HITS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    if hit {
        HITS.fetch_add(1, Relaxed);
        BYTES.fetch_add(size as u64, Relaxed);
    }
    if memory {
        MEMORY.fetch_add(1, Relaxed);
    }
    let requests = REQUESTS.fetch_add(1, Relaxed) + 1;
    if requests % 1024 == 0 {
        tracing::info!(
            requests,
            memory = MEMORY.load(Relaxed),
            hits = HITS.load(Relaxed),
            reused_mb = BYTES.load(Relaxed) >> 20,
            "dstorage: zlib reuse"
        );
    }
}

pub(super) enum Entry<'a> {
    Decoded(Arc<Vec<u8>>),
    Uncached(Scratch),
    Replay(SourceBytes<'a>),
}

impl Entry<'_> {
    pub(super) fn fill(self, request: &Request, out: &mut [u8]) -> Result<usize, HRESULT> {
        let bytes: &[u8] = match &self {
            Self::Decoded(bytes) => bytes,
            Self::Uncached(bytes) => bytes,
            Self::Replay(source) => {
                // A changed reread can succeed with a shorter stream. Replay
                // only on final failure, or the bad stream can taint the tail
                // of a successful request. Recovery copies only verified bytes.
                return recover(request, source, out).or_else(|why| {
                    super::inflate(source, out).map_err(|hr| {
                        super::fail_with_read(request, hr, &format!("zlib ({why})"), Some(source.len()))
                    })
                });
            }
        };
        out[..bytes.len()].copy_from_slice(bytes);
        Ok(bytes.len())
    }
}

/// File reads are stable for the life of the open, read-only, FILE_SHARE_READ
/// handle. A new open always receives a fresh generation, even at the same
/// path and object address. Memory sources can be overwritten between reads.
pub(super) fn serve(request: &Request) -> Option<Result<Entry<'_>, HRESULT>> {
    serve_with_limit(request, budget())
}

fn serve_with_limit(request: &Request, limit: usize) -> Option<Result<Entry<'_>, HRESULT>> {
    if request.options != ZLIB && request.options != (ZLIB | MEMORY_SOURCE) {
        return None;
    }
    let size = request.destination_size;
    if size as usize > MAX_RECORD_BYTES || request.source_size == 0 || request.source.is_null() {
        return None;
    }
    if size < 4096 || size as usize > limit {
        // Keep retryable decodes private even with the cache disabled. A
        // decoder can write past its returned prefix (e.g. libdeflate's wide
        // stores on padded input). Never publish these bytes on success.
        return Some((|| {
            let compressed = super::unpacked_source(request, 0)?;
            let mut data = Scratch::intermediate(size as usize).map_err(|_| {
                super::fail(request, super::E_OUTOFMEMORY, "allocating zlib output")
            })?;
            let Ok(n) = super::inflate(&compressed, &mut data) else {
                return Ok(Entry::Replay(compressed));
            };
            data.truncate(n);
            Ok(Entry::Uncached(data))
        })());
    }
    let memory = request.options & MEMORY_SOURCE != 0;
    let source = if memory {
        // SAFETY: request validation and lifetime are the same as read_source.
        let bytes = unsafe {
            std::slice::from_raw_parts(request.source.cast::<u8>(), request.source_size as usize)
        };
        Source::Memory(*blake3::hash(bytes).as_bytes())
    } else {
        // SAFETY: file reference is held by this worker until completion.
        let file = unsafe { &*request.source.cast::<super::Instance<super::File>>() };
        Source::File {
            generation: file.state.generation,
            offset: request.offset,
            bytes: request.source_size,
        }
    };
    let key = Key { source, size };
    let bucket = shard(&key);
    let hit = bucket.lock().unwrap_or_else(|e| e.into_inner()).get(&key);
    count(hit.is_some(), size as usize, memory);
    if let Some(data) = hit {
        return Some(Ok(Entry::Decoded(data)));
    }
    // No lock held during I/O, decoding or copying to the title. Cache only
    // successful results, and never remember uninitialised destination tails.
    Some((|| {
        let compressed = super::unpacked_source(request, 0)?;
        let mut data = vec![0; size as usize];
        // #820/#827: a decoder may have written part of a block when it
        // fails, with no reliable byte count. Keep the same source alive
        // through recovery and any final replay inside into_destination.
        let Ok(n) = super::inflate(&compressed, &mut data) else {
            return Ok(Entry::Replay(compressed));
        };
        data.truncate(n);

        let decoded = Arc::new(data);
        bucket
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, decoded.clone(), limit);
        Ok(Entry::Decoded(decoded))
    })())
}

/// Failed plain file reads only. Use the original handle for the retry,
/// independently of the decoded cache. Never extend a borrowed memory span.
#[cold]
pub(super) fn recover(request: &Request, source: &[u8], out: &mut [u8]) -> Result<usize, &'static str> {
    if request.options != ZLIB {
        return Err("no archive retry for a memory source");
    }
    let file = request.file_source().ok_or("no file for archive retry")?;
    // SAFETY: queued file requests keep the original file alive until completion.
    let entry = unsafe { &(*file).state };
    retry_archive(
        source,
        out,
        entry.id.as_ref().and_then(super::store::FileId::basename),
        request.offset,
        entry.length.or_else(|| entry.file.metadata().ok().map(|m| m.len())),
        |buf, at| super::read_exact_at(&entry.file, buf, at),
    )
}

// A trailer read or size check can fail after the first decode error.
// Only a terminal decoder error can diagnose the record's contents.
#[derive(Debug, PartialEq, Eq)]
enum RetryError {
    Decode(&'static str),
    Other(&'static str),
}

impl From<&'static str> for RetryError {
    fn from(why: &'static str) -> Self {
        Self::Other(why)
    }
}

impl RetryError {
    fn reason(&self) -> &'static str {
        match *self {
            Self::Decode(why) | Self::Other(why) => why,
        }
    }
}

fn finish_record(source: &mut Vec<u8>, out: &mut [u8], tail: &[u8]) -> Result<usize, RetryError> {
    let tail = &tail[..tail.len().min(4)];
    if source.len() > MAX_RECORD_BYTES - tail.len() {
        return Err(RetryError::Other("record size outside archive retry limits"));
    }
    // A normal Vec growth here can double the buffer for just four bytes.
    source.try_reserve_exact(tail.len()).map_err(|_| "no memory for retry")?;
    source.extend_from_slice(tail);
    let n = super::inflate_zlib(source, out).map_err(RetryError::Decode)?;
    if n != out.len() {
        return Err(RetryError::Other("completed record did not fill destination"));
    }
    Ok(n)
}

// #820: distinguish transient reads from a reproducibly invalid stream.
// Bypass the pool of reopened handles. Only a complete, checksum-verified
// zlib stream can turn a failed request into a successful one.
#[cold]
fn retry_archive(
    source: &[u8],
    output: &mut [u8],
    archive: Option<&str>,
    offset: u64,
    length: Option<u64>,
    mut read: impl FnMut(&mut [u8], u64) -> Result<(), (usize, HRESULT)>,
) -> Result<usize, &'static str> {
    // Uncached requests can have much larger destinations. Bound both
    // scratch buffers before rereading, even for a tiny compressed record.
    if source.is_empty() || source.len() > MAX_RECORD_BYTES || output.len() > MAX_RECORD_BYTES {
        return Err("record size outside archive retry limits");
    }
    let mut fresh = vec![0; source.len()];
    // An I/O error can itself be ERROR_INVALID_DATA. Never interpret it as
    // a decoder failure or try adding a trailer to a partially read buffer.
    let mut read_part = |buf: &mut [u8], at, part| {
        read(buf, at).map_err(|(done, hr)| {
            tracing::warn!(
                archive, offset, part, at, requested = buf.len(), read = done,
                retry_hr = format_args!("{:#010x}", hr as u32),
                "dstorage: archive retry read failed"
            );
            "archive retry read failed"
        })
    };
    read_part(&mut fresh, offset, "record")?;
    let read_len = fresh.len();
    let digest = blake3::hash(&fresh);
    let changed = source != fresh;
    // Leave the first decoder's partial writes intact if either retry fails.
    let mut decoded = Vec::new();
    decoded.try_reserve_exact(output.len()).map_err(|_| "no memory for retry")?;
    decoded.resize(output.len(), 0);
    let mut trailer_read = 0;
    let result = super::inflate_zlib(&fresh, &mut decoded).or_else(|why| {
        // #827: some 64 KiB RPF records omit the end of the four-byte
        // Adler-32 trailer from source_size. Never read beyond EOF.
        if output.len() != 65536 || !archive.is_some_and(|name| name.ends_with(".rpf")) {
            return Err(RetryError::Decode(why));
        }
        let at = offset.checked_add(source.len() as u64).ok_or("record offset overflow")?;
        let available = length.ok_or("archive length unknown")?.saturating_sub(at);
        let tail = available.min(4) as usize;
        if tail == 0 {
            return Err(RetryError::Decode(why));
        }
        let mut extra = [0; 4];
        read_part(&mut extra[..tail], at, "trailer")?;
        trailer_read = tail;
        finish_record(&mut fresh, &mut decoded, &extra[..tail])
    });
    tracing::warn!(
        archive, offset, requested = source.len(), read = read_len, trailer_read,
        digest = %digest, changed, written = result.as_ref().ok().copied(),
        recovered = result.is_ok(), reason = result.as_ref().err().map(RetryError::reason),
        "dstorage: retried archive read with zlib-rs"
    );
    let n = result.map_err(|error| match error {
        RetryError::Decode(_) if !changed && source.iter().all(|&byte| byte == 0) => {
            "archive record was all zeros on both reads"
        }
        _ => error.reason(),
    })?;
    output[..n].copy_from_slice(&decoded[..n]);
    Ok(n)
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{
        Destination, FILE_VTABLE, File, INVALID_DATA, Instance, Object, execute, store,
    };
    use super::*;
    use std::cell::Cell;

    thread_local! {
        pub(in super::super) static NOTIFIED: Cell<Option<(usize, usize)>> = const { Cell::new(None) };
        pub(super) static LIMIT: Cell<Option<usize>> = const { Cell::new(None) };
    }

    fn compressed(len: usize) -> Vec<u8> {
        let mut output = vec![0; zlib_rs::compress_bound(len)];
        let (stream, code) =
            zlib_rs::compress_slice(&mut output, &vec![0x33; len], Default::default());
        assert_eq!(code, zlib_rs::ReturnCode::Ok);
        stream.to_vec()
    }

    // Compare the actual request dispatcher with the cache disabled, on a
    // miss, and on a second request. Observe the post-fill GPU notification
    // on this worker, including when the decoder reports an error.
    fn compare(
        request: Request,
        key: Key,
        expected: Result<(), HRESULT>,
        cacheable: bool,
    ) -> Vec<u8> {
        let mut baseline = Vec::new();
        let size = request.destination_size as usize;
        for limit in [0, MIB, MIB] {
            let mut out = vec![0xa5; size];
            let request = Request {
                destination: out.as_mut_ptr().cast(),
                ..request
            };
            NOTIFIED.set(None);
            LIMIT.set(Some(limit));
            let result = execute(&request, Some(&Destination::Title)).map(drop);
            LIMIT.set(None);
            assert_eq!(result, expected, "{key:?} limit={limit}");
            assert_eq!(NOTIFIED.take(), Some((request.destination as usize, size)));
            if limit == 0 {
                baseline = out;
            } else {
                assert!(out == baseline, "cached output differed from direct output");
                assert_eq!(
                    shard(&key).lock().unwrap().data.contains_key(&key),
                    cacheable
                );
            }
        }
        baseline
    }

    fn memory_request(source: &[u8], size: usize) -> (Request, Key) {
        let request = Request {
            options: ZLIB | MEMORY_SOURCE,
            source: source.as_ptr().cast(),
            offset: 0,
            source_size: source.len() as u32,
            destination_size: size as u32,
            intermediate_size: 0,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        let key = Key {
            source: Source::Memory(*blake3::hash(source).as_bytes()),
            size: size as u32,
        };
        (request, key)
    }

    fn archive(
        source: &[u8],
        missing: usize,
        size: usize,
        expected: Result<(), HRESULT>,
    ) -> Vec<u8> {
        archive_with_first_read(source, missing, size, expected, None)
    }

    fn archive_with_first_read(
        source: &[u8],
        missing: usize,
        size: usize,
        expected: Result<(), HRESULT>,
        first_read: Option<&[u8]>,
    ) -> Vec<u8> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let id = NEXT.fetch_add(1, Relaxed);
        let path = std::env::temp_dir().join(format!("larp-zlib-{}-{id}.rpf", std::process::id()));
        std::fs::write(&path, source).unwrap();
        let handle = std::fs::File::open(&path).unwrap();
        let id = store::FileId::of(path.to_str().unwrap(), &handle);
        let file = Instance {
            base: Object::new("dstorage file", &FILE_VTABLE),
            refs: std::sync::atomic::AtomicU32::new(1),
            state: File::new(handle, id),
        };
        // Feed the pooled reader a different record. Recovery always uses
        // the original handle, so no file needs to change while open.
        let alternate = path.with_extension("first");
        if let Some(bytes) = first_read {
            assert_eq!(bytes.len(), source.len());
            std::fs::write(&alternate, bytes).unwrap();
            let reader = std::fs::File::open(&alternate).unwrap();
            file.state.readers.lock().unwrap().push(reader);
        }
        let (mut request, mut key) = memory_request(source, size);
        request.source = std::ptr::from_ref(&file).cast();
        request.options = ZLIB;
        request.source_size -= missing as u32;
        key.source = Source::File {
            generation: file.state.generation,
            offset: 0,
            bytes: request.source_size,
        };
        let cacheable = expected.is_ok() && missing == 0 && first_read.is_none();
        let out = compare(request, key, expected, cacheable);
        drop(file);
        if first_read.is_some() {
            std::fs::remove_file(alternate).unwrap();
        }
        std::fs::remove_file(path).unwrap();
        out
    }

    #[test]
    fn shorter_verified_reread_cannot_publish_the_failed_decoders_tail() {
        let mut bad = compressed(8192);
        *bad.last_mut().unwrap() ^= 1;
        let mut good = compressed(4096);
        assert!(good.len() <= bad.len());
        good.resize(bad.len(), 0);

        // Prove the original decoder writes past the end of the good stream.
        let mut partial = vec![0xa5; 8192];
        assert_eq!(super::super::inflate(&bad, &mut partial), Err(INVALID_DATA));
        assert_eq!(partial[4096], 0x33);
        Scratch::intermediate(8192).unwrap().fill(0xcc);
        let out = archive_with_first_read(&good, 0, 8192, Ok(()), Some(&bad));
        assert_eq!(&out[..4096], &[0x33; 4096]);
        assert_eq!(&out[4096..], &[0xa5; 4096]);
    }

    #[test]
    fn padded_short_stream_publishes_only_the_returned_prefix() {
        // A fixed-Huffman 'A' followed by enough input padding to exercise
        // libdeflate's fast loop, which stores two bytes for one literal.
        let mut stream = vec![0x78, 0x9c, 0x73, 0x04, 0, 0, 0x42, 0, 0x42];
        stream.extend_from_slice(&[0; 64]);
        let (request, key) = memory_request(&stream, 4096);
        let out = compare(request, key, Ok(()), true);
        assert_eq!(out[0], b'A');
        assert!(out[1..].iter().all(|&byte| byte == 0xa5));
    }

    #[test]
    fn zlib_before_bcpack_exposes_only_the_inflated_bytes_on_reuse() {
        let mut retained = super::super::Scratch::intermediate(16384).unwrap();
        retained.fill(0xa5);
        let at = retained.as_ptr();
        drop(retained);
        let compressed = compressed(4096);
        let (mut request, _) = memory_request(&compressed, 8192);
        request.options |= 1 << 1;
        request.intermediate_size = 8192;
        let packed = super::super::unpacked_source(&request, 1).unwrap();
        assert_eq!(packed.as_ptr(), at);
        assert_eq!(&*packed, &[0x33; 4096]);
    }

    #[test]
    fn damaged_streams_preserve_partial_writes_error_and_untouched_tail() {
        for (size, payload) in [(65536, 65536), (393216, 393216), (393216, 393216 - 4096)] {
            let mut source = compressed(payload);
            *source.last_mut().unwrap() ^= 1;
            let out = archive(&source, 0, size, Err(INVALID_DATA));
            assert!(out[..payload].iter().all(|&b| b == 0x33));
            assert!(out[payload..].iter().rev().take(64).all(|&b| b == 0xa5));
            let (request, key) = memory_request(&source, size);
            let out = compare(request, key, Err(INVALID_DATA), false);
            assert!(out[..payload].iter().all(|&b| b == 0x33));
        }
        let (request, key) = memory_request(b"not a zlib stream", 65536);
        assert!(
            compare(request, key, Err(INVALID_DATA), false)
                .iter()
                .all(|&b| b == 0xa5)
        );
    }

    #[test]
    fn complete_short_and_truncated_records_use_the_same_destination_contract() {
        let full = compressed(65536);
        for missing in 0..=4 {
            let out = archive(&full, missing, 65536, Ok(()));
            assert!(out.iter().all(|&b| b == 0x33));
        }
        archive(&full, 5, 65536, Err(INVALID_DATA));
        archive(&full, 1, 131072, Err(INVALID_DATA));
        let (request, key) = memory_request(&full[..full.len() - 1], 65536);
        compare(request, key, Err(INVALID_DATA), false);
        // Uncacheable output sizes must continue through the ordinary path.
        let (request, key) = memory_request(&full, 4 * MIB + 1);
        let out = compare(request, key, Ok(()), false);
        assert_eq!(out[65536], 0xa5);
        let short = compressed(61440);
        let out = archive(&short, 0, 65536, Ok(()));
        assert!(out[..61440].iter().all(|&b| b == 0x33));
        assert!(out[61440..].iter().all(|&b| b == 0xa5));
    }

    fn key(i: u64) -> Key {
        Key {
            source: Source::File {
                generation: i,
                offset: 0,
                bytes: 4,
            },
            size: 8,
        }
    }
    #[test]
    fn clock_keeps_hot_entries_and_active_copies_survive_eviction() {
        let mut cache = Shard::default();
        for i in 0..2 {
            cache.insert(key(i), Arc::new(vec![i as u8; 8]), 16);
        }
        let hold = cache.get(&key(0)).unwrap();
        cache.insert(key(2), Arc::new(vec![2; 8]), 16);
        assert!(cache.get(&key(1)).is_none());
        assert!(cache.get(&key(0)).is_some());
        for i in 3..9 {
            cache.insert(key(i), Arc::new(vec![i as u8; 8]), 16);
        }
        assert_eq!(hold.as_slice(), &[0; 8]);
        assert_eq!(cache.used, 16);
    }
    #[test]
    fn a_full_clock_rotation_reclaims_only_the_required_bytes() {
        let mut cache = Shard::default();
        for i in 0..4 {
            cache.insert(key(i), Arc::new(vec![i as u8; 8]), 32);
            assert!(cache.get(&key(i)).is_some());
        }
        // Every entry gets one second chance before two cold victims leave.
        cache.insert(key(4), Arc::new(vec![4; 16]), 32);
        assert_eq!(cache.order, [key(2), key(3), key(4)]);
        assert_eq!((cache.used, cache.data.len()), (32, 3));
        assert!(cache.get(&key(0)).is_none());
        assert!(cache.get(&key(1)).is_none());
    }

    #[test]
    fn concurrent_misses_cannot_double_charge_or_override_a_value() {
        let mut cache = Shard::default();
        for _ in 0..4 {
            cache.insert(key(1), Arc::new(vec![3; 8]), 8);
        }
        assert_eq!((cache.used, cache.order.len()), (8, 1));
        assert!(cache.get(&key(2)).is_none());
        assert!(cache.get(&Key { size: 7, ..key(1) }).is_none());
        cache.insert(key(3), Arc::new(vec![0; 9]), 8);
        assert!(cache.get(&key(1)).is_some());
        assert_eq!(budget_mb(Some(8)), 0);
    }

    #[test]
    fn short_archive_trailer_requires_checksum_and_exact_length() {
        // zlib-compressed 4096 x 'A'.
        let data = [
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 255, 173, 16, 61,
        ];
        for missing in 1..=5 {
            let (head, tail) = data.split_at(data.len() - missing);
            let mut out = vec![0; 4096];
            let result = finish_record(&mut head.to_vec(), &mut out, tail);
            if missing == 5 {
                assert!(result.is_err());
            } else {
                assert_eq!(result.unwrap(), 4096);
                assert!(out.iter().all(|&b| b == b'A'));
            }
            assert!(finish_record(&mut head.to_vec(), &mut out, &[0; 4]).is_err());
            assert!(finish_record(&mut head.to_vec(), &mut [0; 4097], tail).is_err());
        }
    }

    #[test]
    fn oversized_retry_is_skipped_before_rereading_or_writing() {
        let mut oversized = vec![0xa5; MAX_RECORD_BYTES + 1];
        let mut small = [0x33; 16];
        assert_eq!(
            retry_archive(&small, &mut oversized, None, 0, None, |_, _| panic!("unexpected reread")),
            Err("record size outside archive retry limits")
        );
        assert_eq!(
            retry_archive(&oversized, &mut small, None, 0, None, |_, _| panic!("unexpected reread")),
            Err("record size outside archive retry limits")
        );
        assert!(oversized.iter().all(|&b| b == 0xa5));
        assert_eq!(small, [0x33; 16]);

        oversized.truncate(MAX_RECORD_BYTES);
        assert_eq!(
            finish_record(&mut oversized, &mut small, &[0; 4]),
            Err(RetryError::Other("record size outside archive retry limits"))
        );
        assert_eq!(oversized.len(), MAX_RECORD_BYTES);
    }

    #[test]
    fn file_retry_requires_a_complete_valid_stream() {
        let good = [
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 255, 173, 16, 61,
        ];
        let mut bad = good;
        bad[27] ^= 1;
        let mut output = vec![0; 8192];
        assert!(super::super::inflate(&bad, &mut output).is_err());
        let retry = retry_archive(&bad, &mut output, None, 123, None, |buf, _| {
            buf.copy_from_slice(&bad);
            Ok(())
        });
        assert_eq!(retry, Err("incorrect data check"));
        output.fill(0xa5);
        let n = retry_archive(&bad, &mut output, Some("test.rpf"), 123, None, |buf, _| {
            buf.copy_from_slice(&good);
            Ok(())
        })
        .unwrap();
        assert_eq!(n, 4096);
        assert_eq!(&output[..n], &[0x41; 4096]);
        assert!(output[n..].iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn zero_record_diagnosis_requires_two_complete_identical_reads() {
        let zeros = [0; 32];
        let mut damaged = zeros;
        damaged[31] = 1;
        let mut out = [0xa5; 4096];
        let raw = |bytes: &[u8]| super::super::inflate_zlib(bytes, &mut [0; 4096]).unwrap_err();
        for (first, second, expected) in [
            (zeros, zeros, "archive record was all zeros on both reads"),
            (damaged, zeros, raw(&zeros)),
            (zeros, damaged, raw(&damaged)),
            (damaged, damaged, raw(&damaged)),
        ] {
            let result = retry_archive(&first, &mut out, None, 0, None, |buf, _| {
                buf.copy_from_slice(&second);
                Ok(())
            });
            assert_eq!(result, Err(expected));
            assert_eq!(out, [0xa5; 4096]);
        }
        assert_eq!(
            retry_archive(&[], &mut out, None, 0, None, |_, _| panic!("unexpected reread")),
            Err("record size outside archive retry limits")
        );
        assert_eq!(
            retry_archive(&zeros, &mut out, None, 0, None, |_, _| Err((8, INVALID_DATA))),
            Err("archive retry read failed")
        );
        // Exercise the dispatcher with caching disabled and enabled.
        archive(&zeros, 0, 4096, Err(INVALID_DATA));
    }

    #[test]
    fn zero_record_diagnosis_excludes_trailer_bytes_and_preserves_io_errors() {
        let mut out = vec![0xa5; 65536];
        for fail_trailer in [false, true] {
            let read = |buf: &mut [u8], at| {
                if at == 0 {
                    buf.fill(0);
                } else {
                    assert_eq!(at, 32);
                    if fail_trailer {
                        return Err((0, INVALID_DATA));
                    }
                    buf.fill(1);
                }
                Ok(())
            };
            let result = retry_archive(&[0; 32], &mut out, Some("test.rpf"), 0, Some(36), read);
            let why = if fail_trailer {
                "archive retry read failed"
            } else {
                "archive record was all zeros on both reads"
            };
            assert_eq!(result, Err(why));
            assert!(out.iter().all(|&b| b == 0xa5));
        }
    }

    #[test]
    fn failed_reread_never_uses_a_partial_record_or_replaces_the_first_writes() {
        let mut record = compressed(65536);
        let mut out = vec![0xa5; 65536];
        let mut calls = 0;
        let result = retry_archive(&record, &mut out, Some("test.rpf"), 123, Some(4096), |buf, at| {
            calls += 1;
            assert_eq!(at, 123);
            buf[..8].copy_from_slice(&record[..8]);
            Err((8, INVALID_DATA))
        });
        assert_eq!(result, Err("archive retry read failed"));
        assert_eq!(calls, 1);
        assert!(out.iter().all(|&b| b == 0xa5));

        // A different, damaged reread can itself produce all 64 KiB before
        // failing its checksum. None of those writes should escape.
        *record.last_mut().unwrap() ^= 1;
        let result = retry_archive(
            &vec![0; record.len()],
            &mut out,
            Some("test.rpf"),
            123,
            Some(4096),
            |buf, at| {
                if at == 123 {
                    buf.copy_from_slice(&record);
                } else {
                    assert_eq!(at, 123 + record.len() as u64);
                    buf.fill(0);
                }
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(out.iter().all(|&b| b == 0xa5));
    }

    #[test]
    fn repeated_decode_matches_bytes_and_never_reuses_a_mutated_memory_source() {
        // Two equal-size compressed streams at the same address, shorter than
        // the destination. A cache hit must not change either written length.
        let mut src: [u8; 28] = [
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 108, 239, 95, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 255, 173, 16, 61,
        ];
        let mut req = Request {
            options: ZLIB | MEMORY_SOURCE,
            source: src.as_ptr().cast(),
            offset: 0,
            source_size: src.len() as u32,
            destination_size: 8192,
            intermediate_size: 0,
            destination: std::ptr::null_mut(),
            _page_offset: 0,
            tag: 0,
            name: std::ptr::null(),
        };
        assert!(matches!(serve_with_limit(&req, 0), Some(Ok(Entry::Uncached(_)))));
        let decoded = |r: &Request| match serve_with_limit(r, MIB).unwrap().unwrap() {
            Entry::Decoded(bytes) => bytes,
            Entry::Uncached(_) => panic!("cacheable stream unexpectedly bypassed the cache"),
            Entry::Replay(_) => panic!("valid stream unexpectedly failed"),
        };
        let first = decoded(&req);
        let again = decoded(&req);
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(first.as_slice(), &[0x41; 4096]);
        src.copy_from_slice(&[
            120, 156, 237, 193, 1, 13, 0, 0, 0, 194, 160, 110, 239, 31, 202, 30, 14, 40, 0, 0, 0,
            160, 115, 3, 15, 60, 32, 61,
        ]);
        req.source = src.as_ptr().cast();
        let changed = decoded(&req);
        assert_eq!(changed.as_slice(), &[0x42; 4096]);
        req.options |= super::super::BCPACK;
        assert!(serve_with_limit(&req, MIB).is_none());
    }

    #[test]
    fn source_ranges_and_output_limits_distinguish_entries() {
        let original = key(1);
        let mut other = original;
        if let Source::File { ref mut offset, .. } = other.source {
            *offset = 65536;
        }
        assert_ne!(original, other);
        if let Source::File {
            ref mut offset,
            ref mut bytes,
            ..
        } = other.source
        {
            *offset = 0;
            *bytes += 1;
        }
        assert_ne!(original, other);
        assert_ne!(original, key(2));
    }
}
