/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded pinned staging overlaps direct file reads with asynchronous GPU uploads.

use std::{
    collections::VecDeque,
    fs::File,
    io,
    path::Path,
    ptr::null_mut,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

use super::{
    NativeResources,
    archive::PayloadFile,
    driver::{
        CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CUDA_ERROR_OUT_OF_MEMORY, Copy2D, Driver, Handle,
    },
    format::{Core, Memory, invalid},
    protobuf::wire,
};
use crate::{Result, startup::Phase};

/// Graph-body record stream. Concrete variants keep the loader statically dispatched: the legacy
/// archive reader and a payload slice reader share one length-prefixed framing.
pub(super) enum RecordReader<'a> {
    Archive(super::archive::Records),
    Slice {
        bytes: Vec<u8>,
        position: usize,
    },
    /// Borrowed length-prefixed graph-body bytes, avoiding buffer copies on in-memory replays.
    Borrowed {
        bytes: &'a [u8],
        position: usize,
    },
    /// Streaming plaintext, used for graph bodies that may be far larger than one buffer.
    Stream(Box<dyn std::io::Read + 'a>),
}

fn read_slice_record<T: prost::Message + Default>(
    bytes: &[u8],
    position: &mut usize,
) -> crate::Result<T> {
    let start = *position;
    let prefix = bytes
        .get(start..start + 4)
        .ok_or_else(|| invalid("truncated graph record"))?;
    let size = u32::from_le_bytes(prefix.try_into().unwrap()) as usize;
    if size > MAX_RECORD {
        return Err(invalid("invalid graph record size"));
    }
    let body = bytes
        .get(start + 4..start + 4 + size)
        .ok_or_else(|| invalid("truncated graph record"))?;
    *position = start + 4 + size;
    T::decode(body).map_err(|_| invalid("invalid graph record"))
}

impl RecordReader<'_> {
    pub fn read<T: prost::Message + Default>(&mut self) -> crate::Result<T> {
        match self {
            RecordReader::Archive(records) => records.read(),
            RecordReader::Stream(reader) => {
                use std::io::Read as _;
                let mut prefix = [0u8; 4];
                reader
                    .read_exact(&mut prefix)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                let size = u32::from_le_bytes(prefix) as usize;
                if size > MAX_RECORD {
                    return Err(invalid("invalid graph record size"));
                }
                let mut body = vec![0u8; size];
                reader
                    .read_exact(&mut body)
                    .map_err(|e| invalid(format!("truncated graph record: {e}")))?;
                T::decode(body.as_slice()).map_err(|_| invalid("invalid graph record"))
            }
            RecordReader::Slice { bytes, position } => read_slice_record(bytes, position),
            RecordReader::Borrowed { bytes, position } => read_slice_record(bytes, position),
        }
    }
    pub fn finish(mut self) -> crate::Result<()> {
        match self {
            RecordReader::Archive(records) => records.finish(),
            RecordReader::Stream(ref mut reader) => {
                use std::io::Read as _;
                let mut extra = [0u8; 1];
                match reader.read(&mut extra) {
                    Ok(0) => Ok(()),
                    Ok(_) => Err(invalid("trailing graph record bytes")),
                    Err(error) => Err(invalid(format!("read graph record: {error}"))),
                }
            }
            RecordReader::Slice { bytes, position } => {
                if position == bytes.len() {
                    Ok(())
                } else {
                    Err(invalid("trailing graph record bytes"))
                }
            }
            RecordReader::Borrowed { bytes, position } => {
                if position == bytes.len() {
                    Ok(())
                } else {
                    Err(invalid("trailing graph record bytes"))
                }
            }
        }
    }
}

/// The read surface the loader needs from whatever opened a core: the legacy archive or a
/// payload-format source over pinned reader files. Both resolve a resource key to one container
/// range, so the upload path is shared.
pub(super) trait Files: Sync {
    fn span<'a>(&self, core: &'a Core, key: &str) -> crate::Result<&'a wire::Span>;
    fn source(&self, span: &wire::Span) -> crate::Result<(&PayloadFile, u64)>;
    fn read(&self, core: &Core, key: &str) -> crate::Result<Vec<u8>>;
    fn records<'a>(&'a self, core: &Core, key: &str) -> crate::Result<RecordReader<'a>>;
    fn path(&self) -> &std::path::Path;
    /// Index of the container holding `span` in this source's pinned-file order.
    fn source_index(&self, span: &wire::Span) -> crate::Result<usize>;
    /// A filesystem path a child process or Windows API can open for this resource.
    fn asset_path(&self, span: &wire::Span) -> crate::Result<std::path::PathBuf>;
    fn release_page_cache(&self);
    /// Files whose unbuffered read exclusion must outlive the model.
    fn retained_files(&self) -> crate::Result<Vec<std::sync::Arc<std::fs::File>>>;
    /// Direct-I/O handles for this source's containers, used by embedding readers.
    fn direct_files(
        &self,
    ) -> Box<dyn Iterator<Item = crate::Result<std::sync::Arc<std::fs::File>>> + '_>;
    /// Direct-I/O handle for one container by `source_index`, avoiding opening unrelated files.
    fn direct_file(&self, index: usize) -> crate::Result<std::sync::Arc<std::fs::File>> {
        self.direct_files()
            .nth(index)
            .transpose()?
            .ok_or_else(|| invalid("payload container index out of range"))
    }
    fn validate(&self, core: &Core) -> crate::Result<()>;
    /// Streaming plaintext of one resource: decompressed for executables, direct for stored bytes.
    /// Inspection digests through this so a resource is never materialized.
    #[cfg_attr(not(any(test, feature = "test-tools")), allow(dead_code))]
    fn resource_reader<'a>(
        &'a self,
        core: &Core,
        key: &str,
    ) -> crate::Result<Box<dyn std::io::Read + 'a>>;
}

const MAX_CHUNK: usize = 8 << 20;
const MIN_CHUNK: usize = 1 << 20;
const MAX_STRIDED_WHOLE_RECORD: usize = 16 << 20;
const MAX_RECORD: usize = 1 << 20;
const MIN_READERS: usize = 4;
pub(super) const READERS: usize = 8;
const MAX_STAGING_BYTES: usize = 128 << 20;
const MIN_STAGING_BYTES: usize = 16 << 20;
const BLOCK: usize = 4096;
/// Row-width threshold below which 2D/3D `Memory::Device` strided uploads stage through a
/// temporary device bounce buffer and scatter via device-to-device `cuMemcpy2DAsync_v2`.
/// Host-to-device `cuMemcpy2DAsync_v2` degrades sharply for narrow row widths below 256 bytes
/// (especially non-power-of-two widths such as 96 or 192 bytes), whereas contiguous H2D upload
/// followed by device-to-device scatter sustains full PCIe bandwidth.
const NARROW_H2D_2D_WIDTH: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IoPlan {
    chunk_bytes: usize,
    scratch_chunk_bytes: usize,
    readers: usize,
    slots: usize,
    per_rank_budget: usize,
}

pub(super) struct DeviceLoadPlan {
    chunks: Vec<Chunk>,
    plan: IoPlan,
    /// Virtual-address `(start, end)` intervals of initialized non-weight spans eligible for
    /// pointer-table scanning during startup payload loading.
    scan_spans: Vec<(u64, u64)>,
    /// True when the owning rank shares one physical DRAM pool between CPU and GPU, so any
    /// temporary device bounce allocation counts against `plan.per_rank_budget`.
    unified_memory: bool,
}

impl DeviceLoadPlan {
    #[cfg(test)]
    pub(super) fn empty() -> Self {
        Self {
            chunks: Vec::new(),
            plan: IoPlan {
                chunk_bytes: MIN_CHUNK,
                scratch_chunk_bytes: MIN_CHUNK,
                readers: 1,
                slots: 1,
                per_rank_budget: MIN_CHUNK,
            },
            scan_spans: Vec::new(),
            unified_memory: false,
        }
    }

    #[cfg(test)]
    pub(super) fn single_contiguous_for_test(
        file: Arc<File>,
        destination: u64,
        nbytes: usize,
    ) -> Self {
        let chunk_bytes = nbytes.max(MIN_CHUNK);
        Self {
            chunks: vec![Chunk {
                file,
                file_offset: 0,
                nbytes,
                target: ChunkTarget::Contiguous {
                    destination,
                    memory: Memory::Device,
                    scan_span: None,
                    alloc_offset: 0,
                },
            }],
            plan: IoPlan {
                chunk_bytes,
                scratch_chunk_bytes: chunk_bytes,
                readers: 1,
                slots: 1,
                per_rank_budget: chunk_bytes,
            },
            scan_spans: Vec::new(),
            unified_memory: false,
        }
    }

    pub(super) fn planned_bytes(&self) -> u64 {
        planned_bytes(&self.chunks)
    }

    /// Replace every chunk's container handle with a deduplicated direct-I/O handle so retaining
    /// the reload plan across serving never keeps buffered startup descriptors open.
    pub(super) fn rebind_to_direct(&mut self) -> Result<()> {
        let mut reopened: std::collections::HashMap<usize, Arc<File>> =
            std::collections::HashMap::new();
        for chunk in &mut self.chunks {
            let key = Arc::as_ptr(&chunk.file) as usize;
            let direct = match reopened.get(&key) {
                Some(file) => Arc::clone(file),
                None => {
                    let file = Arc::new(crate::os::direct_reopen(&chunk.file).map_err(|error| {
                        invalid(format!("open core payload for direct reload: {error}"))
                    })?);
                    reopened.insert(key, Arc::clone(&file));
                    file
                }
            };
            chunk.file = direct;
        }
        Ok(())
    }
}

pub(super) struct HostLoadPlan {
    pub(super) chunks: Vec<Chunk>,
    pub(super) readers: usize,
    pub(super) scratch_slots: usize,
    pub(super) scan_spans: Vec<(u64, u64)>,
}

impl HostLoadPlan {
    pub(super) fn planned_bytes(&self) -> u64 {
        planned_bytes(&self.chunks)
    }
}

#[cfg(test)]
pub(super) fn test_mapped_host_chunk(
    file: Arc<File>,
    file_offset: u64,
    destination: u64,
    nbytes: usize,
) -> Chunk {
    Chunk {
        file,
        file_offset,
        nbytes,
        target: ChunkTarget::Contiguous {
            destination,
            memory: Memory::MappedHost,
            scan_span: None,
            alloc_offset: 0,
        },
    }
}

pub(super) fn planned_bytes(chunks: &[Chunk]) -> u64 {
    chunks.iter().map(|chunk| chunk.nbytes as u64).sum()
}

#[cfg(target_os = "linux")]
fn detect_optimal_io_size(file: &File) -> usize {
    use std::os::unix::fs::MetadataExt as _;

    let Ok(meta) = file.metadata() else {
        return 0;
    };
    let dev = meta.dev();
    let major = libc::major(dev);
    let minor = libc::minor(dev);
    for suffix in ["queue/optimal_io_size", "../queue/optimal_io_size"] {
        let path = format!("/sys/dev/block/{major}:{minor}/{suffix}");
        if let Ok(text) = std::fs::read_to_string(path)
            && let Ok(bytes) = text.trim().parse::<usize>()
            && bytes >= BLOCK
            && bytes <= MAX_CHUNK
            && bytes % BLOCK == 0
        {
            return bytes;
        }
    }
    0
}

#[cfg(not(target_os = "linux"))]
fn detect_optimal_io_size(_file: &File) -> usize {
    0
}

fn available_host_memory_bytes() -> Option<u64> {
    super::memory::host_ram_bytes().map(|snapshot| snapshot.free)
}

fn max_chunk_for_budget(per_rank_budget: usize) -> usize {
    let max_chunk_two_slots = (per_rank_budget / 2).saturating_sub(2 * BLOCK) & !(BLOCK - 1);
    let max_chunk_one_slot = per_rank_budget.saturating_sub(2 * BLOCK) & !(BLOCK - 1);
    if max_chunk_two_slots >= BLOCK {
        max_chunk_two_slots
    } else {
        max_chunk_one_slot.max(BLOCK)
    }
}

fn choose_io_plan(
    ranks: usize,
    cpus: usize,
    optimal_io_size: usize,
    available_host_ram: Option<u64>,
    payload_bytes: u64,
    needs_staging: bool,
) -> IoPlan {
    let ranks = ranks.max(1);
    let cpus = cpus.max(1);
    let readers = (cpus / ranks).clamp(MIN_READERS, READERS);

    let valid_hint = (optimal_io_size >= BLOCK
        && optimal_io_size <= MAX_CHUNK
        && optimal_io_size % BLOCK == 0)
        .then_some(optimal_io_size);

    let mut chunk_bytes = if ranks == 1 {
        MAX_CHUNK
    } else {
        (MAX_CHUNK / ranks).clamp(MIN_CHUNK, MAX_CHUNK)
    };
    if let Some(hint) = valid_hint {
        let up = chunk_bytes.next_multiple_of(hint);
        chunk_bytes = if up <= MAX_CHUNK {
            up
        } else {
            MAX_CHUNK - (MAX_CHUNK % hint)
        };
    }
    chunk_bytes = chunk_bytes.next_multiple_of(BLOCK);

    let total_budget = available_host_ram
        .map(|ram| ((ram / 200) as usize).clamp(MIN_STAGING_BYTES, MAX_STAGING_BYTES))
        .unwrap_or(MAX_STAGING_BYTES);
    let per_rank_budget = total_budget / ranks;
    let mut budgeted_chunk = max_chunk_for_budget(per_rank_budget);
    if let Some(hint) = valid_hint
        && budgeted_chunk >= hint
    {
        budgeted_chunk -= budgeted_chunk % hint;
    }
    if needs_staging {
        chunk_bytes = chunk_bytes.min(budgeted_chunk);
    }

    if payload_bytes > 0 && payload_bytes < chunk_bytes as u64 {
        chunk_bytes = (payload_bytes as usize)
            .next_multiple_of(BLOCK)
            .clamp(BLOCK, chunk_bytes);
    }
    let scratch_chunk_bytes = if needs_staging {
        chunk_bytes
    } else {
        chunk_bytes.min(budgeted_chunk)
    };

    let slots = if !needs_staging {
        0
    } else {
        let staging_slot_bytes = chunk_bytes.saturating_add(2 * BLOCK);
        let budget_slots = (per_rank_budget / staging_slot_bytes).max(1);
        readers.saturating_mul(2).min(budget_slots)
    };

    IoPlan {
        chunk_bytes,
        scratch_chunk_bytes,
        readers,
        slots,
        per_rank_budget,
    }
}

fn effective_device_bounce_bytes(
    plan: IoPlan,
    chunk_size: usize,
    required_bounce_bytes: usize,
    unified_memory: bool,
) -> usize {
    if unified_memory && chunk_size.saturating_add(required_bounce_bytes) > plan.per_rank_budget {
        0
    } else {
        required_bounce_bytes
    }
}

fn device_staging_slots(
    plan: IoPlan,
    chunk_count: usize,
    chunk_size: usize,
    unified_device_bounce_bytes: usize,
) -> usize {
    let host_budget = plan
        .per_rank_budget
        .saturating_sub(unified_device_bounce_bytes);
    let budget_slots = (host_budget / chunk_size.max(1)).max(1);
    plan.slots.min(budget_slots).min(chunk_count).max(1)
}

fn host_scratch_slots(plan: IoPlan, chunks: &[Chunk]) -> usize {
    let max_scratch_read = chunks
        .iter()
        .filter(|chunk| !chunk.can_read_direct_into_host())
        .map(|chunk| chunk.read_range().2)
        .max()
        .unwrap_or(0);
    if max_scratch_read == 0 {
        return 0;
    }
    (plan.per_rank_budget / max_scratch_read)
        .max(1)
        .min(plan.readers)
}

struct AlignedBuffer {
    address: usize,
    len: usize,
}

impl AlignedBuffer {
    fn new(len: usize) -> Result<Self> {
        #[cfg(unix)]
        {
            let align = BLOCK.max(crate::os::page_size());
            let len = len.max(BLOCK).next_multiple_of(align);
            // SAFETY: Anonymous private mapping with kernel-chosen address; `munmap` in
            // `Drop` returns physical pages immediately to the OS without heap-arena retention.
            let ptr = unsafe {
                libc::mmap(
                    null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(invalid(format!(
                    "allocate aligned I/O buffer: {}",
                    io::Error::last_os_error()
                )));
            }
            Ok(Self {
                address: ptr as usize,
                len,
            })
        }
        #[cfg(not(unix))]
        {
            let len = len.max(BLOCK).next_multiple_of(BLOCK);
            let address = crate::os::allocate_aligned(len)
                .map_err(|error| invalid(format!("allocate aligned I/O buffer: {error}")))?;
            Ok(Self { address, len })
        }
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.address as *mut u8
    }

    fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    fn fill(&mut self, value: u8) {
        // SAFETY: `address` owns `len` writable bytes until Drop.
        unsafe { std::ptr::write_bytes(self.as_mut_ptr(), value, self.len) };
    }

    #[cfg(test)]
    unsafe fn as_slice(&self) -> &[u8] {
        // SAFETY: Caller guarantees all `len` bytes are initialized.
        unsafe { std::slice::from_raw_parts(self.address as *const u8, self.len) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: Matches `libc::mmap(..., self.len, ...)` in `AlignedBuffer::new`.
        unsafe {
            libc::munmap(self.address as *mut libc::c_void, self.len);
        }
        #[cfg(not(unix))]
        // SAFETY: Matches `allocate_aligned(self.len)`.
        unsafe {
            crate::os::free_aligned(self.address, self.len);
        }
    }
}

struct BouncePoolState {
    free: Vec<AlignedBuffer>,
    allocated: usize,
    cancelled: bool,
}

/// Bounds concurrent `AlignedBuffer` scratch allocations for non-direct `MappedHost` reads
/// while allowing aligned zero-copy reads to run at full concurrency without allocating.
struct BouncePool {
    state: Mutex<BouncePoolState>,
    ready: Condvar,
    limit: usize,
}

struct BounceLease<'a> {
    pool: &'a BouncePool,
    buffer: Option<AlignedBuffer>,
}

impl BouncePool {
    fn new(limit: usize) -> Self {
        Self {
            state: Mutex::new(BouncePoolState {
                free: Vec::new(),
                allocated: 0,
                cancelled: false,
            }),
            ready: Condvar::new(),
            limit: limit.max(1),
        }
    }

    fn cancel(&self) {
        let mut state = self.state.lock().unwrap();
        state.cancelled = true;
        self.ready.notify_all();
    }

    fn acquire(&self, min_len: usize, cancel: &AtomicBool) -> Result<Option<BounceLease<'_>>> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.cancelled || cancel.load(Ordering::Acquire) {
                state.cancelled = true;
                self.ready.notify_all();
                return Ok(None);
            }
            if let Some(buf) = state.free.pop() {
                drop(state);
                if buf.len >= min_len {
                    return Ok(Some(BounceLease {
                        pool: self,
                        buffer: Some(buf),
                    }));
                }
                // Release the smaller buffer before allocating a larger one so peak aggregate
                // scratch bytes stay within `limit * max_scratch_read`.
                drop(buf);
                return match AlignedBuffer::new(min_len) {
                    Ok(grown) => Ok(Some(BounceLease {
                        pool: self,
                        buffer: Some(grown),
                    })),
                    Err(error) => {
                        let mut state = self.state.lock().unwrap();
                        state.allocated -= 1;
                        self.ready.notify_one();
                        Err(error)
                    }
                };
            }
            if state.allocated < self.limit {
                state.allocated += 1;
                drop(state);
                return match AlignedBuffer::new(min_len) {
                    Ok(buf) => Ok(Some(BounceLease {
                        pool: self,
                        buffer: Some(buf),
                    })),
                    Err(error) => {
                        let mut state = self.state.lock().unwrap();
                        state.allocated -= 1;
                        self.ready.notify_one();
                        Err(error)
                    }
                };
            }
            state = self.ready.wait(state).unwrap();
        }
    }
}

impl BounceLease<'_> {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buffer.as_mut().unwrap().as_mut_ptr()
    }

    fn len(&self) -> usize {
        self.buffer.as_ref().unwrap().len()
    }
}

impl Drop for BounceLease<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            let mut state = self.pool.state.lock().unwrap();
            state.free.push(buf);
            self.pool.ready.notify_one();
        }
    }
}

struct Staging<'a> {
    driver: &'a Driver,
    buffers: Vec<Handle>,
    events: Vec<Handle>,
    stream: Handle,
    device_bounce: u64,
    device_bounce_len: usize,
}

impl<'a> Staging<'a> {
    unsafe fn new(
        driver: &'a Driver,
        count: usize,
        chunk: usize,
        device_bounce_bytes: usize,
    ) -> Result<Self> {
        let mut result = Self {
            driver,
            buffers: vec![],
            events: vec![],
            stream: null_mut(),
            device_bounce: 0,
            device_bounce_len: 0,
        };
        // SAFETY: The caller has made the owning CUDA context current. Partial
        // construction retains every allocated resource for Drop.
        unsafe {
            driver.check(
                "cuStreamCreate",
                (driver.stream_create)(&mut result.stream, 1),
            )?;
            for _ in 0..count {
                let mut buffer = null_mut();
                driver.check(
                    "cuMemHostAlloc",
                    (driver.host_allocate)(&mut buffer, chunk, 0),
                )?;
                result.buffers.push(buffer);
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                result.events.push(event);
            }
            if device_bounce_bytes > 0 {
                let mut bounce = 0u64;
                let status = (driver.allocate)(&mut bounce, device_bounce_bytes);
                if status == 0 {
                    result.device_bounce = bounce;
                    result.device_bounce_len = device_bounce_bytes;
                } else if status != CUDA_ERROR_OUT_OF_MEMORY {
                    driver.check("cuMemAlloc_v2", status)?;
                }
            }
        }
        Ok(result)
    }
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        // SAFETY: Readers have joined before staging is dropped. A failed drain
        // retains the buffers because an upload may still reference them.
        unsafe {
            if !self.stream.is_null() && (self.driver.stream_sync)(self.stream) != 0 {
                return;
            }
            if self.device_bounce != 0 {
                (self.driver.free)(self.device_bounce);
            }
            for event in &self.events {
                (self.driver.event_destroy)(*event);
            }
            for buffer in &self.buffers {
                (self.driver.host_free)(*buffer);
            }
            if !self.stream.is_null() {
                (self.driver.stream_destroy)(self.stream);
            }
        }
    }
}

#[derive(Clone)]
struct StridedChunkField {
    destination_base: u64,
    destination_stride: usize,
    source_offset: usize,
    nbytes: usize,
    inner_count: usize,
    inner_source_stride: usize,
    inner_destination_stride: usize,
    memory: Memory,
    scan_span: Option<usize>,
    alloc_offset_base: usize,
}

#[derive(Clone, Copy)]
enum CopySource {
    Host(*const std::ffi::c_void),
    Device(u64),
}

impl CopySource {
    /// Advance the source address by `offset` bytes within the same backing allocation.
    ///
    /// # Safety
    /// When `self` is `CopySource::Host`, `offset` must stay within the allocated host object.
    unsafe fn byte_add(self, offset: usize) -> Self {
        match self {
            Self::Host(ptr) => Self::Host(unsafe { ptr.byte_add(offset) }),
            Self::Device(ptr) => Self::Device(ptr + offset as u64),
        }
    }
}

/// Build a host-to-device or device-to-device `Copy2D` descriptor for `cuMemcpy2DAsync_v2`.
fn strided_copy_2d(
    source: CopySource,
    src_pitch: usize,
    dst_device: u64,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
) -> Copy2D {
    let (src_memory_type, src_host, src_device) = match source {
        CopySource::Host(ptr) => (CU_MEMORYTYPE_HOST, ptr, 0),
        CopySource::Device(ptr) => (CU_MEMORYTYPE_DEVICE, std::ptr::null(), ptr),
    };
    Copy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type,
        src_host,
        src_device,
        src_array: null_mut(),
        src_pitch,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: null_mut(),
        dst_device,
        dst_array: null_mut(),
        dst_pitch,
        width_in_bytes,
        height,
    }
}

fn field_has_narrow_2d_copy(
    record_count: usize,
    field: &StridedChunkField,
    unified_memory: bool,
) -> bool {
    matches!(field.memory, Memory::Device)
        && field.nbytes < NARROW_H2D_2D_WIDTH
        && (field.inner_count > 1 || record_count > 1)
        && (!unified_memory || (field.nbytes != 64 && field.nbytes % 128 != 0))
}

fn narrow_field_bounce_span(
    record_stride: usize,
    record_count: usize,
    field: &StridedChunkField,
) -> usize {
    if field.inner_count == 1 {
        record_count
            .saturating_sub(1)
            .saturating_mul(record_stride)
            .saturating_add(field.nbytes)
    } else {
        field
            .inner_count
            .saturating_sub(1)
            .saturating_mul(field.inner_source_stride)
            .saturating_add(field.nbytes)
    }
}

fn chunk_device_payload_bytes(record_count: usize, fields: &[StridedChunkField]) -> usize {
    fields
        .iter()
        .filter(|field| matches!(field.memory, Memory::Device))
        .fold(0usize, |acc, field| {
            acc.saturating_add(
                record_count
                    .saturating_mul(field.inner_count)
                    .saturating_mul(field.nbytes),
            )
        })
}

fn chunk_uses_whole_bounce(
    chunk_nbytes: usize,
    record_stride: usize,
    record_count: usize,
    fields: &[StridedChunkField],
) -> bool {
    let mut device_bytes = 0usize;
    let mut sparse_h2d_bytes = 0usize;
    for field in fields {
        if !matches!(field.memory, Memory::Device) {
            continue;
        }
        let payload_bytes = record_count
            .saturating_mul(field.inner_count)
            .saturating_mul(field.nbytes);
        device_bytes = device_bytes.saturating_add(payload_bytes);
        let field_h2d = if field_has_narrow_2d_copy(record_count, field, false) {
            let span = narrow_field_bounce_span(record_stride, record_count, field);
            if field.inner_count == 1 {
                span
            } else {
                record_count.saturating_mul(span)
            }
        } else {
            payload_bytes
        };
        sparse_h2d_bytes = sparse_h2d_bytes.saturating_add(field_h2d);
    }
    sparse_h2d_bytes >= chunk_nbytes || device_bytes.saturating_mul(2) >= chunk_nbytes
}

/// Returns `(required_bounce_bytes, whole_bounce)` for one strided chunk.
///
/// Returns `(0, false)` when the chunk is ineligible for device bounce staging. On unified-memory
/// GPUs, eligibility is decided per chunk: only dense chunks (`device_bytes * 2 >= chunk_nbytes`)
/// containing at least one eligible narrow `< 256 B` 2D/3D `Memory::Device` field (`nbytes != 64
/// && nbytes % 128 != 0`) use whole-chunk bounce, uploading the chunk once and scattering every
/// `Memory::Device` field in that chunk (including wide or 64/128-byte sibling fields) from device
/// memory. Sparse chunks and chunks without an eligible narrow field stay on direct H2D copies to
/// avoid redundant DRAM traffic and staging-slot loss.
fn chunk_device_bounce_bytes(
    chunk_nbytes: usize,
    record_stride: usize,
    record_count: usize,
    fields: &[StridedChunkField],
    unified_memory: bool,
) -> (usize, bool) {
    if !fields
        .iter()
        .any(|field| field_has_narrow_2d_copy(record_count, field, unified_memory))
    {
        return (0, false);
    }
    if unified_memory {
        let device_bytes = chunk_device_payload_bytes(record_count, fields);
        if device_bytes.saturating_mul(2) >= chunk_nbytes {
            (chunk_nbytes, true)
        } else {
            (0, false)
        }
    } else if chunk_uses_whole_bounce(chunk_nbytes, record_stride, record_count, fields) {
        (chunk_nbytes, true)
    } else {
        let max_span = fields
            .iter()
            .filter(|field| field_has_narrow_2d_copy(record_count, field, false))
            .map(|field| narrow_field_bounce_span(record_stride, record_count, field))
            .max()
            .unwrap_or(0);
        (max_span, false)
    }
}

fn required_device_bounce_bytes(chunks: &[Chunk], unified_memory: bool) -> usize {
    chunks
        .iter()
        .filter_map(|chunk| match &chunk.target {
            ChunkTarget::Strided {
                record_stride,
                record_count,
                fields,
            } => Some(
                chunk_device_bounce_bytes(
                    chunk.nbytes,
                    *record_stride,
                    *record_count,
                    fields,
                    unified_memory,
                )
                .0,
            ),
            ChunkTarget::Contiguous { .. } => None,
        })
        .max()
        .unwrap_or(0)
}

/// Upload one `Memory::Device` strided field from a contiguous host or device chunk buffer.
///
/// # Safety
/// `source` must address the chunk's readable payload bytes, every destination range must remain
/// live until `stream` drains, and the owning CUDA context must be current.
unsafe fn upload_strided_field(
    driver: &Driver,
    stream: Handle,
    source: CopySource,
    record_stride: usize,
    record_count: usize,
    field: &StridedChunkField,
) -> Result<()> {
    unsafe {
        if record_count == 1 && field.inner_count == 1 {
            match source.byte_add(field.source_offset) {
                CopySource::Host(src) => driver.check(
                    "cuMemcpyHtoDAsync_v2",
                    (driver.upload_async)(field.destination_base, src, field.nbytes, stream),
                ),
                CopySource::Device(src) => driver.check(
                    "cuMemcpyAsync",
                    (driver.memcpy_async)(field.destination_base, src, field.nbytes, stream),
                ),
            }
        } else if field.inner_count == 1 {
            let copy = strided_copy_2d(
                source.byte_add(field.source_offset),
                record_stride,
                field.destination_base,
                field.destination_stride,
                field.nbytes,
                record_count,
            );
            driver.check("cuMemcpy2DAsync_v2", (driver.upload_2d_async)(&copy, stream))
        } else {
            for record in 0..record_count {
                let rec_base = record * record_stride;
                let copy = strided_copy_2d(
                    source.byte_add(rec_base + field.source_offset),
                    field.inner_source_stride,
                    field.destination_base + (record * field.destination_stride) as u64,
                    field.inner_destination_stride,
                    field.nbytes,
                    field.inner_count,
                );
                driver.check("cuMemcpy2DAsync_v2", (driver.upload_2d_async)(&copy, stream))?;
            }
            Ok(())
        }
    }
}

/// Stage one narrow `Memory::Device` strided field through `device_bounce` and scatter via D2D.
///
/// # Safety
/// `host_chunk` must address the chunk's readable pinned host bytes, `device_bounce` must hold
/// at least `narrow_field_bounce_span(record_stride, record_count, field)` bytes, every
/// destination range must remain live until `stream` drains, and the owning CUDA context must be
/// current.
unsafe fn upload_narrow_strided_field_via_bounce(
    driver: &Driver,
    stream: Handle,
    host_chunk: *const std::ffi::c_void,
    device_bounce: u64,
    record_stride: usize,
    record_count: usize,
    field: &StridedChunkField,
) -> Result<()> {
    let span = narrow_field_bounce_span(record_stride, record_count, field);
    unsafe {
        if field.inner_count == 1 {
            driver.check(
                "cuMemcpyHtoDAsync_v2",
                (driver.upload_async)(
                    device_bounce,
                    host_chunk.byte_add(field.source_offset),
                    span,
                    stream,
                ),
            )?;
            let copy = strided_copy_2d(
                CopySource::Device(device_bounce),
                record_stride,
                field.destination_base,
                field.destination_stride,
                field.nbytes,
                record_count,
            );
            driver.check("cuMemcpy2DAsync_v2", (driver.upload_2d_async)(&copy, stream))
        } else {
            for record in 0..record_count {
                let rec_base = record * record_stride;
                driver.check(
                    "cuMemcpyHtoDAsync_v2",
                    (driver.upload_async)(
                        device_bounce,
                        host_chunk.byte_add(rec_base + field.source_offset),
                        span,
                        stream,
                    ),
                )?;
                let copy = strided_copy_2d(
                    CopySource::Device(device_bounce),
                    field.inner_source_stride,
                    field.destination_base + (record * field.destination_stride) as u64,
                    field.inner_destination_stride,
                    field.nbytes,
                    field.inner_count,
                );
                driver.check("cuMemcpy2DAsync_v2", (driver.upload_2d_async)(&copy, stream))?;
            }
            Ok(())
        }
    }
}

enum ChunkTarget {
    Contiguous {
        destination: u64,
        memory: Memory,
        scan_span: Option<usize>,
        alloc_offset: usize,
    },
    Strided {
        record_stride: usize,
        record_count: usize,
        fields: Vec<StridedChunkField>,
    },
}

pub(super) struct Chunk {
    file: Arc<File>,
    file_offset: u64,
    nbytes: usize,
    target: ChunkTarget,
}

/// Read at least `required` bytes starting at `offset` into raw writable storage of
/// `buffer_len` bytes without constructing a Rust byte slice over uninitialized memory.
///
/// # Safety
/// `dst` must be valid for writes of `buffer_len` bytes and `required <= buffer_len`.
unsafe fn read_full_at_raw(
    file: &File,
    offset: u64,
    dst: *mut u8,
    buffer_len: usize,
    required: usize,
) -> io::Result<()> {
    debug_assert!(required <= buffer_len);
    let mut done = 0usize;
    while done < required {
        let read = unsafe {
            crate::os::read_at_raw(
                file,
                dst.add(done),
                buffer_len - done,
                offset + done as u64,
            )
        };
        match read {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short model payload read",
                ));
            }
            Ok(n) => {
                done += n;
                if done < required && done % BLOCK != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "short model payload read",
                    ));
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

impl Chunk {
    fn read_range(&self) -> (u64, usize, usize) {
        let skip = self.file_offset as usize % BLOCK;
        (
            self.file_offset - skip as u64,
            skip,
            (skip + self.nbytes).next_multiple_of(BLOCK),
        )
    }

    fn can_read_direct_into_host(&self) -> bool {
        matches!(
            self.target,
            ChunkTarget::Contiguous {
                destination,
                memory: Memory::MappedHost,
                ..
            } if self.nbytes > 0
                && self.file_offset % BLOCK as u64 == 0
                && destination % BLOCK as u64 == 0
                && self.nbytes % BLOCK == 0
        )
    }

    fn required_gate_index(&self, gate: &RegistrationGate) -> usize {
        match &self.target {
            ChunkTarget::Contiguous { destination, .. } => {
                gate.required_index(*destination, self.nbytes)
            }
            ChunkTarget::Strided {
                record_count,
                fields,
                ..
            } => {
                if *record_count == 0 {
                    return 0;
                }
                fields
                    .iter()
                    .map(|field| {
                        let span_bytes = (*record_count - 1)
                            .saturating_mul(field.destination_stride)
                            .saturating_add(
                                field
                                    .inner_count
                                    .saturating_sub(1)
                                    .saturating_mul(field.inner_destination_stride),
                            )
                            .saturating_add(field.nbytes);
                        gate.required_index(field.destination_base, span_bytes)
                    })
                    .max()
                    .unwrap_or(0)
            }
        }
    }

    /// Read this chunk's `BLOCK`-aligned range into raw writable storage of at least
    /// `self.read_range().2` bytes and expose a slice over only the filled payload bytes.
    ///
    /// # Safety
    /// `dst` must be valid for reads and writes of `capacity` bytes (with
    /// `capacity >= self.read_range().2`) for lifetime `'a` and unaliased for this call.
    unsafe fn read_into_raw<'a>(
        &self,
        file: &File,
        dst: *mut u8,
        capacity: usize,
    ) -> io::Result<&'a [u8]> {
        let (offset, skip, nbytes) = self.read_range();
        debug_assert!(capacity >= nbytes);
        let required = skip + self.nbytes;
        unsafe {
            read_full_at_raw(file, offset, dst, nbytes, required)?;
            // SAFETY: `read_full_at_raw` filled at least `skip + self.nbytes` bytes
            // starting at `dst`, so `dst.add(skip)..dst.add(skip + self.nbytes)` is
            // initialized even on a partial-final-block read.
            Ok(std::slice::from_raw_parts(dst.add(skip), self.nbytes))
        }
    }

    #[cfg(test)]
    fn read<'a>(&self, file: &File, buffer: &'a mut [u8]) -> io::Result<&'a [u8]> {
        let (_, _, nbytes) = self.read_range();
        assert!(buffer.len() >= nbytes);
        // SAFETY: `buffer` is uniquely borrowed for `'a` and has at least `nbytes` writable bytes.
        unsafe { self.read_into_raw(file, buffer.as_mut_ptr(), buffer.len()) }
    }

    /// Read a `BLOCK`-aligned `MappedHost` chunk directly into its mapped destination.
    ///
    /// # Safety
    /// `destination..destination + self.nbytes` must be live, writable, `BLOCK`-aligned host
    /// memory disjoint from every concurrent reader.
    unsafe fn read_direct_into_host(&self, file: &File, destination: u64) -> io::Result<()> {
        unsafe {
            read_full_at_raw(
                file,
                self.file_offset,
                destination as *mut u8,
                self.nbytes,
                self.nbytes,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_span_chunks(
    chunks: &mut Vec<Chunk>,
    file: &Arc<File>,
    mut file_offset: u64,
    mut destination: u64,
    mut remaining: usize,
    chunk_bytes: usize,
    scratch_chunk_bytes: usize,
    memory: Memory,
    scan_span: Option<usize>,
    mut alloc_offset: usize,
) {
    if matches!(memory, Memory::MappedHost)
        && remaining >= BLOCK
        && file_offset % BLOCK as u64 == destination % BLOCK as u64
    {
        let head = ((BLOCK as u64 - (file_offset % BLOCK as u64)) % BLOCK as u64) as usize;
        if head > 0 && head < remaining {
            chunks.push(Chunk {
                file: file.clone(),
                file_offset,
                nbytes: head,
                target: ChunkTarget::Contiguous {
                    destination,
                    memory,
                    scan_span,
                    alloc_offset,
                },
            });
            file_offset += head as u64;
            destination += head as u64;
            alloc_offset += head;
            remaining -= head;
        }
        let aligned_body = remaining - (remaining % BLOCK);
        let mut start = 0;
        while start < aligned_body {
            let nbytes = chunk_bytes.min(aligned_body - start);
            chunks.push(Chunk {
                file: file.clone(),
                file_offset: file_offset + start as u64,
                nbytes,
                target: ChunkTarget::Contiguous {
                    destination: destination + start as u64,
                    memory,
                    scan_span,
                    alloc_offset: alloc_offset + start,
                },
            });
            start += nbytes;
        }
        file_offset += aligned_body as u64;
        destination += aligned_body as u64;
        alloc_offset += aligned_body;
        remaining -= aligned_body;
    }
    let staged_limit = scratch_chunk_bytes.max(BLOCK);
    let mut start = 0;
    while start < remaining {
        let mut nbytes = staged_limit.min(remaining - start);
        if start + nbytes < remaining {
            // Align interior chunk split boundaries to 8 bytes so 8-byte-aligned 64-bit pointers
            // inside unaligned (`alloc_offset % 8 != 0`) `InitialState` spans never straddle a
            // chunk split and escape `contains_interval_address`.
            let rem = (alloc_offset + start + nbytes) % 8;
            if rem != 0 && nbytes > rem {
                nbytes -= rem;
            }
        }
        chunks.push(Chunk {
            file: file.clone(),
            file_offset: file_offset + start as u64,
            nbytes,
            target: ChunkTarget::Contiguous {
                destination: destination + start as u64,
                memory,
                scan_span,
                alloc_offset: alloc_offset + start,
            },
        });
        start += nbytes;
    }
}

fn within_record_fields_are_block_dense(fields: &[StridedChunkField]) -> bool {
    if fields.is_empty() {
        return false;
    }
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(fields.len());
    for field in fields {
        if field.inner_count > 1 && field.inner_source_stride.saturating_sub(field.nbytes) >= BLOCK {
            return false;
        }
        let end = field
            .source_offset
            .saturating_add(
                field
                    .inner_count
                    .saturating_sub(1)
                    .saturating_mul(field.inner_source_stride),
            )
            .saturating_add(field.nbytes);
        spans.push((field.source_offset, end));
    }
    spans.sort_unstable_by_key(|&(start, end)| (start, end));
    let mut cur_end = spans[0].1;
    for &(start, end) in &spans[1..] {
        if start.saturating_sub(cur_end) >= BLOCK {
            return false;
        }
        cur_end = cur_end.max(end);
    }
    true
}

fn chunk_is_coalesceable(chunk: &Chunk) -> bool {
    if chunk.can_read_direct_into_host() {
        return false;
    }
    match &chunk.target {
        ChunkTarget::Contiguous { .. } => true,
        ChunkTarget::Strided { record_count: 1, .. } => true,
        ChunkTarget::Strided {
            record_count,
            fields,
            ..
        } => {
            *record_count > 1
                && fields.len() == 1
                && fields[0].inner_count == 1
                && fields[0].source_offset == 0
        }
    }
}

fn push_shifted_fields(out: &mut Vec<StridedChunkField>, chunk: Chunk, base_offset: u64) {
    let shift = (chunk.file_offset - base_offset) as usize;
    match chunk.target {
        ChunkTarget::Contiguous {
            destination,
            memory,
            scan_span,
            alloc_offset,
        } => out.push(StridedChunkField {
            destination_base: destination,
            destination_stride: 0,
            source_offset: shift,
            nbytes: chunk.nbytes,
            inner_count: 1,
            inner_source_stride: 0,
            inner_destination_stride: 0,
            memory,
            scan_span,
            alloc_offset_base: alloc_offset,
        }),
        ChunkTarget::Strided {
            record_count: 1,
            fields,
            ..
        } => {
            out.reserve(fields.len());
            for mut field in fields {
                field.source_offset += shift;
                out.push(field);
            }
        }
        ChunkTarget::Strided {
            record_stride,
            record_count,
            mut fields,
        } => {
            let mut field = fields.pop().unwrap();
            field.source_offset = shift;
            field.inner_count = record_count;
            field.inner_source_stride = record_stride;
            field.inner_destination_stride = field.destination_stride;
            field.destination_stride = 0;
            out.push(field);
        }
    }
}

/// Coalesce non-direct strided field chunks whose direct-I/O `BLOCK`-aligned read ranges overlap
/// or touch, keeping each merged chunk within `max_span` bytes.
fn coalesce_strided_chunks(mut chunks: Vec<Chunk>, max_span: usize) -> Vec<Chunk> {
    if chunks.len() <= 1 {
        return chunks;
    }
    chunks.sort_by_key(|chunk| (chunk.file_offset, chunk.nbytes));
    let mut out: Vec<Chunk> = Vec::with_capacity(chunks.len());
    for next in chunks {
        let can_merge = if let Some(prev) = out.last() {
            if Arc::ptr_eq(&prev.file, &next.file)
                && chunk_is_coalesceable(prev)
                && chunk_is_coalesceable(&next)
            {
                let prev_end = prev.file_offset + prev.nbytes as u64;
                let prev_aligned_end = prev_end.next_multiple_of(BLOCK as u64);
                let next_aligned_start = next.file_offset - (next.file_offset % BLOCK as u64);
                let merged_end = prev_end.max(next.file_offset + next.nbytes as u64);
                prev_aligned_end >= next_aligned_start
                    && merged_end.saturating_sub(prev.file_offset) <= max_span as u64
            } else {
                false
            }
        } else {
            false
        };
        if can_merge {
            let prev = out.last_mut().unwrap();
            let base_offset = prev.file_offset;
            let merged_end = (prev.file_offset + prev.nbytes as u64)
                .max(next.file_offset + next.nbytes as u64);
            let merged_nbytes = (merged_end - base_offset) as usize;
            if let ChunkTarget::Strided {
                record_stride,
                record_count: 1,
                fields,
            } = &mut prev.target
            {
                *record_stride = 0;
                prev.nbytes = merged_nbytes;
                push_shifted_fields(fields, next, base_offset);
            } else {
                let prev = out.pop().unwrap();
                let file = prev.file.clone();
                let mut fields = Vec::with_capacity(2);
                push_shifted_fields(&mut fields, prev, base_offset);
                push_shifted_fields(&mut fields, next, base_offset);
                out.push(Chunk {
                    file,
                    file_offset: base_offset,
                    nbytes: merged_nbytes,
                    target: ChunkTarget::Strided {
                        record_stride: 0,
                        record_count: 1,
                        fields,
                    },
                });
            }
        } else {
            out.push(next);
        }
    }
    out
}

fn tier_io_plan<F: Files>(
    files: &F,
    core: &Core,
    ranks: usize,
    memory_filter: Memory,
) -> Result<IoPlan> {
    tier_io_plan_with_ram(files, core, ranks, memory_filter, available_host_memory_bytes())
}

fn tier_io_plan_with_ram<F: Files>(
    files: &F,
    core: &Core,
    ranks: usize,
    memory_filter: Memory,
    available_host_ram: Option<u64>,
) -> Result<IoPlan> {
    let mut payload_bytes = core.strided_read_bytes_for(memory_filter);
    let mut first_file: Option<Arc<File>> = None;
    for allocation in &core.allocations {
        if allocation.memory != memory_filter {
            continue;
        }
        let stored = allocation.stored_bytes() as u64;
        if stored == 0 {
            continue;
        }
        payload_bytes = payload_bytes.saturating_add(stored);
        if first_file.is_none() {
            if let Some(source) = allocation.sources.first() {
                let span = files.span(core, &source.resource)?;
                first_file = Some(files.source(span)?.0.file.clone());
            } else if let Some(file) = &allocation.file {
                let span = files.span(core, file)?;
                first_file = Some(files.source(span)?.0.file.clone());
            }
        }
    }
    if first_file.is_none() {
        for strided in &core.strided_initializers {
            let matches_tier = strided.fields.iter().any(|field| {
                core.allocations
                    .iter()
                    .find(|a| a.name == field.allocation)
                    .is_some_and(|a| a.memory == memory_filter)
            });
            if matches_tier {
                let span = files.span(core, &strided.resource)?;
                first_file = Some(files.source(span)?.0.file.clone());
                break;
            }
        }
    }
    let cpus = thread::available_parallelism().map_or(READERS, usize::from);
    let optimal_io_size = first_file
        .as_deref()
        .map_or(0, detect_optimal_io_size);
    Ok(choose_io_plan(
        ranks,
        cpus,
        optimal_io_size,
        available_host_ram,
        payload_bytes,
        matches!(memory_filter, Memory::Device),
    ))
}

type TierChunkPlan = (Vec<Chunk>, Vec<(u64, u64)>);

fn collect_tier_chunks<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    plan: IoPlan,
    memory_filter: Memory,
) -> Result<TierChunkPlan> {
    collect_tier_chunks_for_addresses_with_scratch(
        |name| owner.allocations[name].address,
        files,
        core,
        plan.chunk_bytes,
        plan.scratch_chunk_bytes,
        memory_filter,
    )
}

#[cfg(test)]
fn collect_tier_chunks_for_addresses<F: Files>(
    alloc_address: impl Fn(&str) -> u64,
    files: &F,
    core: &Core,
    chunk_bytes: usize,
    memory_filter: Memory,
) -> Result<Vec<Chunk>> {
    collect_tier_chunks_for_addresses_with_scratch(
        alloc_address,
        files,
        core,
        chunk_bytes,
        chunk_bytes,
        memory_filter,
    )
    .map(|(chunks, _)| chunks)
}

fn collect_tier_chunks_for_addresses_with_scratch<F: Files>(
    alloc_address: impl Fn(&str) -> u64,
    files: &F,
    core: &Core,
    chunk_bytes: usize,
    scratch_chunk_bytes: usize,
    memory_filter: Memory,
) -> Result<TierChunkPlan> {
    let mut chunks = Vec::new();
    let mut scan_spans: Vec<(u64, u64)> = Vec::new();
    let mut register_scan_span = |start: u64, nbytes: usize| -> Result<Option<usize>> {
        if nbytes < 8 {
            return Ok(None);
        }
        let end = start
            .checked_add(nbytes as u64)
            .ok_or_else(|| invalid("scan span virtual address overflow"))?;
        let idx = scan_spans.len();
        scan_spans.push((start, end));
        Ok(Some(idx))
    };
    for allocation in &core.allocations {
        if allocation.memory != memory_filter {
            continue;
        }
        if allocation.is_payload_bound() {
            let base_address = alloc_address(&allocation.name);
            // Every span names the payload resource that supplies it, so initializations that draw
            // from several payloads stay exact: no ordering or contiguity is assumed across spans.
            for (source, [offset, nbytes]) in allocation.sources.iter().zip(allocation.spans()) {
                let span = files.span(core, &source.resource)?;
                let (file, base) = files.source(span)?;
                let file_offset = base
                    .checked_add(source.offset)
                    .ok_or_else(|| invalid("allocation source offset overflow"))?;
                let destination = base_address + offset as u64;
                let scan_span = if source.is_weight_payload {
                    None
                } else {
                    register_scan_span(destination, nbytes)?
                };
                push_span_chunks(
                    &mut chunks,
                    &file.file,
                    file_offset,
                    destination,
                    nbytes,
                    chunk_bytes,
                    scratch_chunk_bytes,
                    allocation.memory,
                    scan_span,
                    offset,
                );
            }
            continue;
        }
        let Some(file) = &allocation.file else {
            continue;
        };
        let base_address = alloc_address(&allocation.name);
        let span = files.span(core, file)?;
        let (source, mut file_offset) = files.source(span)?;
        for [offset, nbytes] in allocation.spans() {
            let destination = base_address + offset as u64;
            let scan_span = register_scan_span(destination, nbytes)?;
            push_span_chunks(
                &mut chunks,
                &source.file,
                file_offset,
                destination,
                nbytes,
                chunk_bytes,
                scratch_chunk_bytes,
                allocation.memory,
                scan_span,
                offset,
            );
            file_offset += nbytes as u64;
        }
    }
    let strided_chunk_bytes = scratch_chunk_bytes.max(BLOCK);
    for strided in &core.strided_initializers {
        let mut resolved_fields = Vec::new();
        let mut other_tier_spans: Vec<(usize, usize)> = Vec::new();
        for field in &strided.fields {
            let Some(allocation) = core.allocations.iter().find(|a| a.name == field.allocation)
            else {
                return Err(invalid("strided initializer names an absent allocation"));
            };
            if allocation.memory != memory_filter {
                let inner_count = field.inner_count.max(1);
                let end = field
                    .source_offset
                    .saturating_add((inner_count - 1).saturating_mul(field.inner_source_stride))
                    .saturating_add(field.nbytes);
                other_tier_spans.push((field.source_offset, end));
                continue;
            }
            let destination_base = alloc_address(&field.allocation)
                .checked_add(field.destination_offset as u64)
                .ok_or_else(|| invalid("strided initializer destination address overflow"))?;
            let inner_count = field.inner_count.max(1);
            let scan_span = if strided.is_weight_payload {
                None
            } else {
                let total_span = strided
                    .record_count
                    .saturating_sub(1)
                    .checked_mul(field.destination_stride)
                    .and_then(|outer| {
                        inner_count
                            .saturating_sub(1)
                            .checked_mul(field.inner_destination_stride)
                            .and_then(|inner| outer.checked_add(inner))
                    })
                    .and_then(|span| span.checked_add(field.nbytes))
                    .ok_or_else(|| invalid("strided initializer destination span overflow"))?;
                register_scan_span(destination_base, total_span)?
            };
            resolved_fields.push(StridedChunkField {
                destination_base,
                destination_stride: field.destination_stride,
                source_offset: field.source_offset,
                nbytes: field.nbytes,
                inner_count,
                inner_source_stride: field.inner_source_stride,
                inner_destination_stride: field.inner_destination_stride,
                memory: allocation.memory,
                scan_span,
                alloc_offset_base: field.destination_offset,
            });
        }
        if resolved_fields.is_empty() {
            continue;
        }
        let has_other_tier = !other_tier_spans.is_empty();
        let span = files.span(core, &strided.resource)?;
        let (file, base) = files.source(span)?;
        let base_offset = base
            .checked_add(strided.offset)
            .ok_or_else(|| invalid("strided initializer source offset overflow"))?;
        let whole_record_limit = strided_chunk_bytes.min(MAX_STRIDED_WHOLE_RECORD);
        let tier_min_start = resolved_fields
            .iter()
            .map(|field| field.source_offset)
            .min()
            .unwrap();
        let tier_max_end = resolved_fields
            .iter()
            .map(|field| {
                field
                    .source_offset
                    .saturating_add(
                        field
                            .inner_count
                            .saturating_sub(1)
                            .saturating_mul(field.inner_source_stride),
                    )
                    .saturating_add(field.nbytes)
            })
            .max()
            .unwrap();
        let tier_record_span = tier_max_end - tier_min_start;
        let inter_record_gap = strided.record_stride.saturating_sub(tier_record_span);
        if !has_other_tier
            && strided.record_stride > 0
            && strided.record_stride <= whole_record_limit
        {
            let records_per_chunk = (strided_chunk_bytes / strided.record_stride).max(1);
            for first_record in (0..strided.record_count).step_by(records_per_chunk) {
                let count = records_per_chunk.min(strided.record_count - first_record);
                let file_offset = base_offset
                    .checked_add((first_record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                let fields: Vec<StridedChunkField> = resolved_fields
                    .iter()
                    .map(|field| {
                        let advance = first_record * field.destination_stride;
                        StridedChunkField {
                            destination_base: field.destination_base + advance as u64,
                            alloc_offset_base: field.alloc_offset_base + advance,
                            ..*field
                        }
                    })
                    .collect();
                chunks.push(Chunk {
                    file: file.file.clone(),
                    file_offset,
                    nbytes: count * strided.record_stride,
                    target: ChunkTarget::Strided {
                        record_stride: strided.record_stride,
                        record_count: count,
                        fields,
                    },
                });
            }
        } else if has_other_tier
            && strided.record_stride > 0
            && strided.record_stride <= whole_record_limit
            && tier_record_span <= strided_chunk_bytes
            && inter_record_gap < BLOCK
            && within_record_fields_are_block_dense(&resolved_fields)
        {
            // When consecutive records of a mixed-tier initializer share or touch 4 KiB
            // direct-I/O blocks with no >= BLOCK intra-record holes, batch records into bounded
            // strided reads so each 4 KiB block is read once per tier and GPU uploads stay 2D.
            let records_per_chunk =
                ((strided_chunk_bytes - tier_record_span) / strided.record_stride) + 1;
            for first_record in (0..strided.record_count).step_by(records_per_chunk) {
                let count = records_per_chunk.min(strided.record_count - first_record);
                let file_offset = base_offset
                    .checked_add((first_record as u64) * (strided.record_stride as u64))
                    .and_then(|off| off.checked_add(tier_min_start as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                let fields: Vec<StridedChunkField> = resolved_fields
                    .iter()
                    .map(|field| {
                        let advance = first_record * field.destination_stride;
                        StridedChunkField {
                            destination_base: field.destination_base + advance as u64,
                            source_offset: field.source_offset - tier_min_start,
                            alloc_offset_base: field.alloc_offset_base + advance,
                            ..*field
                        }
                    })
                    .collect();
                chunks.push(Chunk {
                    file: file.file.clone(),
                    file_offset,
                    nbytes: (count - 1) * strided.record_stride + tier_record_span,
                    target: ChunkTarget::Strided {
                        record_stride: strided.record_stride,
                        record_count: count,
                        fields,
                    },
                });
            }
        } else {
            // Mixed-tier records with >= BLOCK gaps or records wider than the chunk budget
            // strip-mine by field and then coalesce adjacent/block-overlapping reads within the
            // chunk bound so shared 4 KiB blocks are read once per tier.
            let mut strided_chunks = Vec::new();
            for record in 0..strided.record_count {
                let record_file_offset = base_offset
                    .checked_add((record as u64) * (strided.record_stride as u64))
                    .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                for field in &resolved_fields {
                    let advance = record * field.destination_stride;
                    let rec_src_base = record_file_offset
                        .checked_add(field.source_offset as u64)
                        .ok_or_else(|| invalid("strided initializer file offset overflow"))?;
                    let rec_dst_base = field.destination_base + advance as u64;
                    let rec_alloc_base = field.alloc_offset_base + advance;
                    let field_end = field
                        .source_offset
                        .saturating_add(
                            field
                                .inner_count
                                .saturating_sub(1)
                                .saturating_mul(field.inner_source_stride),
                        )
                        .saturating_add(field.nbytes);
                    let inner_gap = field.inner_source_stride.saturating_sub(field.nbytes);
                    let other_in_inner_gap = has_other_tier
                        && inner_gap >= BLOCK
                        && other_tier_spans
                            .iter()
                            .any(|&(os, oe)| os < field_end && oe > field.source_offset);
                    if field.inner_count > 1
                        && field.inner_source_stride <= strided_chunk_bytes
                        && !other_in_inner_gap
                    {
                        let inners_per_chunk =
                            (strided_chunk_bytes / field.inner_source_stride).max(1);
                        for first_inner in (0..field.inner_count).step_by(inners_per_chunk) {
                            let inner_batch = inners_per_chunk.min(field.inner_count - first_inner);
                            let file_offset = rec_src_base
                                .checked_add(
                                    (first_inner as u64) * (field.inner_source_stride as u64),
                                )
                                .ok_or_else(|| {
                                    invalid("strided initializer file offset overflow")
                                })?;
                            let inner_dst_advance = first_inner * field.inner_destination_stride;
                            // Bound the read to the last inner run's exact byte end so trailing
                            // padding between inner runs cannot read past the source slice.
                            let span_nbytes =
                                (inner_batch - 1) * field.inner_source_stride + field.nbytes;
                            strided_chunks.push(Chunk {
                                file: file.file.clone(),
                                file_offset,
                                nbytes: span_nbytes,
                                target: ChunkTarget::Strided {
                                    record_stride: field.inner_source_stride,
                                    record_count: inner_batch,
                                    fields: vec![StridedChunkField {
                                        destination_base: rec_dst_base + inner_dst_advance as u64,
                                        destination_stride: field.inner_destination_stride,
                                        source_offset: 0,
                                        nbytes: field.nbytes,
                                        inner_count: 1,
                                        inner_source_stride: 0,
                                        inner_destination_stride: 0,
                                        memory: field.memory,
                                        scan_span: field.scan_span,
                                        alloc_offset_base: rec_alloc_base + inner_dst_advance,
                                    }],
                                },
                            });
                        }
                    } else {
                        for inner in 0..field.inner_count {
                            let inner_src_base = rec_src_base
                                .checked_add((inner as u64) * (field.inner_source_stride as u64))
                                .ok_or_else(|| {
                                    invalid("strided initializer file offset overflow")
                                })?;
                            let inner_dst_advance = inner * field.inner_destination_stride;
                            push_span_chunks(
                                &mut strided_chunks,
                                &file.file,
                                inner_src_base,
                                rec_dst_base + inner_dst_advance as u64,
                                field.nbytes,
                                chunk_bytes,
                                strided_chunk_bytes,
                                field.memory,
                                field.scan_span,
                                rec_alloc_base + inner_dst_advance,
                            );
                        }
                    }
                }
            }
            chunks.extend(coalesce_strided_chunks(strided_chunks, strided_chunk_bytes));
        }
    }
    Ok((chunks, scan_spans))
}

/// Virtual-address spans of initialized non-weight payload tables that matched a tracked
/// virtual address interval set during loading.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct ScannedTables {
    pub peer_spans: Vec<(u64, u64)>,
    pub unready_spans: Vec<(u64, u64)>,
}

#[inline]
fn mark_interval_hit(
    bytes: &[u8],
    scan_span: Option<usize>,
    alloc_offset: usize,
    intervals: &[(u64, u64)],
    flagged: &[AtomicBool],
) {
    if let Some(span_index) = scan_span
        && !intervals.is_empty()
        && !flagged[span_index].load(Ordering::Relaxed)
        && super::contains_interval_address(bytes, intervals, Some(alloc_offset))
    {
        flagged[span_index].store(true, Ordering::Relaxed);
    }
}

/// Scan a loaded chunk for tracked pointer-table intervals and copy `MappedHost` targets on CPU.
///
/// # Safety
/// Every `MappedHost` destination in `chunk` must address live, disjoint writable host memory
/// covering the validated range for the duration of this call.
unsafe fn apply_chunk_cpu(
    chunk: &Chunk,
    bytes: &[u8],
    peer_intervals: &[(u64, u64)],
    peer_flagged: &[AtomicBool],
    unready_intervals: &[(u64, u64)],
    unready_flagged: &[AtomicBool],
) {
    match &chunk.target {
        ChunkTarget::Contiguous {
            destination,
            memory,
            scan_span,
            alloc_offset,
        } => {
            mark_interval_hit(
                bytes,
                *scan_span,
                *alloc_offset,
                peer_intervals,
                peer_flagged,
            );
            mark_interval_hit(
                bytes,
                *scan_span,
                *alloc_offset,
                unready_intervals,
                unready_flagged,
            );
            if matches!(memory, Memory::MappedHost) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        bytes.as_ptr(),
                        *destination as *mut u8,
                        chunk.nbytes,
                    );
                }
            }
        }
        ChunkTarget::Strided {
            record_stride,
            record_count,
            fields,
        } => {
            for record in 0..*record_count {
                let rec_base = record * *record_stride;
                for field in fields {
                    for inner in 0..field.inner_count {
                        let src_off =
                            rec_base + field.source_offset + inner * field.inner_source_stride;
                        let dst_off = record * field.destination_stride
                            + inner * field.inner_destination_stride;
                        let src = &bytes[src_off..src_off + field.nbytes];
                        let alloc_offset = field.alloc_offset_base + dst_off;
                        mark_interval_hit(
                            src,
                            field.scan_span,
                            alloc_offset,
                            peer_intervals,
                            peer_flagged,
                        );
                        mark_interval_hit(
                            src,
                            field.scan_span,
                            alloc_offset,
                            unready_intervals,
                            unready_flagged,
                        );
                        if matches!(field.memory, Memory::MappedHost) {
                            let dst = field.destination_base + dst_off as u64;
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    dst as *mut u8,
                                    field.nbytes,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Coordinates pipelined `cuMemHostRegister_v2` chunks with `MappedHost` `O_DIRECT` readers so
/// readers never issue DMA into an unregistered chunk while avoiding CUDA context lock stalls
/// during `Device` weight uploads.
pub(super) struct RegistrationGate {
    state: Mutex<(usize, bool)>,
    ready: Condvar,
    chunk_ends: Vec<u64>,
}

impl RegistrationGate {
    pub(super) fn new(chunk_ends: Vec<u64>) -> Self {
        Self {
            state: Mutex::new((0, false)),
            ready: Condvar::new(),
            chunk_ends,
        }
    }

    pub(super) fn required_index(&self, destination: u64, nbytes: usize) -> usize {
        if self.chunk_ends.is_empty() || nbytes == 0 {
            return 0;
        }
        let last_byte = destination.saturating_add((nbytes - 1) as u64);
        self.chunk_ends
            .partition_point(|&end| end <= last_byte)
            .min(self.chunk_ends.len() - 1)
    }

    pub(super) fn advance(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        self.ready.notify_all();
    }

    pub(super) fn close(&self) {
        let mut state = self.state.lock().unwrap();
        state.1 = true;
        self.ready.notify_all();
    }

    pub(super) fn wait_for(&self, required: usize, cancel: &AtomicBool) -> bool {
        if self.chunk_ends.is_empty() {
            return !cancel.load(Ordering::Acquire);
        }
        let mut state = self.state.lock().unwrap();
        while state.0 <= required && !state.1 && !cancel.load(Ordering::Acquire) {
            state = self.ready.wait(state).unwrap();
        }
        state.0 > required && !cancel.load(Ordering::Acquire)
    }
}

/// Collect `MappedHost` payload chunks and their runtime I/O plan for background loading.
pub(super) fn collect_mapped_host_chunks<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    ranks: usize,
    gate: Option<&RegistrationGate>,
) -> Result<HostLoadPlan> {
    let plan = tier_io_plan(files, core, ranks, Memory::MappedHost)?;
    let (mut chunks, scan_spans) = collect_tier_chunks(owner, files, core, plan, Memory::MappedHost)?;
    if let Some(gate) = gate {
        // Stable sort by registration chunk index so O_DIRECT readers stream chunks in the
        // exact order cuMemHostRegister_v2 publishes them, while preserving sequential file
        // order within each registration chunk.
        chunks.sort_by_cached_key(|chunk| chunk.required_gate_index(gate));
    }
    let scratch_slots = host_scratch_slots(plan, &chunks);
    let has_direct = chunks.iter().any(Chunk::can_read_direct_into_host);
    let readers = if has_direct {
        plan.readers
    } else {
        scratch_slots.max(1).min(plan.readers)
    };
    Ok(HostLoadPlan {
        chunks,
        readers,
        scratch_slots,
        scan_spans,
    })
}

/// Load `MappedHost` payload chunks without touching CUDA contexts or GPU staging.
///
/// When `peer_intervals` is nonempty, returns the virtual-address spans whose loaded
/// `MappedHost` bytes contain an address within a `Memory::Peer` interval.
///
/// # Safety
/// Every chunk destination must reference live, writable, disjoint mapped host memory
/// that remains mapped until this function returns.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn load_mapped_host_chunks(
    chunks: &[Chunk],
    path: &Path,
    phase: &Phase,
    readers: usize,
    scratch_slots: usize,
    cancel: &AtomicBool,
    gate: Option<&RegistrationGate>,
    peer_intervals: &[(u64, u64)],
    scan_spans: &[(u64, u64)],
) -> Result<Vec<(u64, u64)>> {
    unsafe {
        load_mapped_host_chunks_with_unready(
            chunks,
            path,
            phase,
            readers,
            scratch_slots,
            cancel,
            gate,
            peer_intervals,
            &[],
            scan_spans,
        )
    }
    .map(|scanned| scanned.peer_spans)
}

/// Load `MappedHost` payload chunks and scan loaded words against both `peer_intervals` and
/// `unready_intervals` in one pass.
///
/// # Safety
/// Every chunk destination must reference live, writable, disjoint mapped host memory
/// that remains mapped until this function returns.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn load_mapped_host_chunks_with_unready(
    chunks: &[Chunk],
    path: &Path,
    phase: &Phase,
    readers: usize,
    scratch_slots: usize,
    cancel: &AtomicBool,
    gate: Option<&RegistrationGate>,
    peer_intervals: &[(u64, u64)],
    unready_intervals: &[(u64, u64)],
    scan_spans: &[(u64, u64)],
) -> Result<ScannedTables> {
    if chunks.is_empty() {
        return Ok(ScannedTables::default());
    }
    let worker_count = readers.min(chunks.len()).max(1);
    let bounce_pool = BouncePool::new(scratch_slots.max(1));
    let next = AtomicUsize::new(0);
    let first_error: Mutex<Option<crate::Error>> = Mutex::new(None);
    let peer_flagged: Vec<AtomicBool> = if peer_intervals.is_empty() {
        Vec::new()
    } else {
        (0..scan_spans.len())
            .map(|_| AtomicBool::new(false))
            .collect()
    };
    let unready_flagged: Vec<AtomicBool> = if unready_intervals.is_empty() {
        Vec::new()
    } else {
        (0..scan_spans.len())
            .map(|_| AtomicBool::new(false))
            .collect()
    };
    thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::with_capacity(worker_count);
        for index in 0..worker_count {
            let next = &next;
            let first_error = &first_error;
            let peer_flagged = &peer_flagged;
            let unready_flagged = &unready_flagged;
            let bounce_pool = &bounce_pool;
            let path = path.to_path_buf();
            workers.push(
                thread::Builder::new()
                    .name(format!("flare-host-reader-{index}"))
                    .spawn_scoped(scope, move || {
                        let mut direct: Option<(usize, File)> = None;
                        loop {
                            if cancel.load(Ordering::Acquire) {
                                break;
                            }
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= chunks.len() {
                                break;
                            }
                            let chunk = &chunks[idx];
                            if let Some(gate) = gate {
                                let required = chunk.required_gate_index(gate);
                                if !gate.wait_for(required, cancel) {
                                    if !cancel.load(Ordering::Acquire) {
                                        cancel.store(true, Ordering::Release);
                                        bounce_pool.cancel();
                                        let mut slot = first_error.lock().unwrap();
                                        if slot.is_none() {
                                            *slot = Some(invalid(
                                                "mapped host registration closed before chunk was ready",
                                            ));
                                        }
                                    }
                                    break;
                                }
                            }
                            let result = (|| -> Result<()> {
                                phase.check_cancelled()?;
                                let key = Arc::as_ptr(&chunk.file) as usize;
                                if !matches!(direct, Some((cached, _)) if cached == key) {
                                    direct = None;
                                    let reopened = crate::os::direct_reopen(&chunk.file).map_err(
                                        |error| {
                                            invalid(format!(
                                                "open core payload for direct I/O: {error}"
                                            ))
                                        },
                                    )?;
                                    direct = Some((key, reopened));
                                }
                                let file = &direct.as_ref().unwrap().1;
                                if let ChunkTarget::Contiguous {
                                    destination,
                                    scan_span,
                                    alloc_offset,
                                    ..
                                } = &chunk.target
                                    && chunk.can_read_direct_into_host()
                                {
                                    // SAFETY: Caller guarantees destination is live, writable,
                                    // BLOCK-aligned, and disjoint across chunks.
                                    unsafe { chunk.read_direct_into_host(file, *destination) }
                                        .map_err(|error| {
                                            invalid(format!(
                                                "read {} at {}: {error}",
                                                path.display(),
                                                chunk.file_offset
                                            ))
                                        })?;
                                    if let Some(span_index) = *scan_span {
                                        let need_peer = !peer_intervals.is_empty()
                                            && !peer_flagged[span_index].load(Ordering::Relaxed);
                                        let need_unready = !unready_intervals.is_empty()
                                            && !unready_flagged[span_index].load(Ordering::Relaxed);
                                        if need_peer || need_unready {
                                            let bytes = unsafe {
                                                std::slice::from_raw_parts(
                                                    *destination as *const u8,
                                                    chunk.nbytes,
                                                )
                                            };
                                            if need_peer {
                                                mark_interval_hit(
                                                    bytes,
                                                    Some(span_index),
                                                    *alloc_offset,
                                                    peer_intervals,
                                                    peer_flagged,
                                                );
                                            }
                                            if need_unready {
                                                mark_interval_hit(
                                                    bytes,
                                                    Some(span_index),
                                                    *alloc_offset,
                                                    unready_intervals,
                                                    unready_flagged,
                                                );
                                            }
                                        }
                                    }
                                } else {
                                    let (_, _, nbytes) = chunk.read_range();
                                    let Some(mut lease) = bounce_pool.acquire(nbytes, cancel)?
                                    else {
                                        return Ok(());
                                    };
                                    let ptr = lease.as_mut_ptr();
                                    let cap = lease.len();
                                    // SAFETY: `lease` exclusively owns `cap >= nbytes` writable
                                    // bytes until dropped.
                                    let bytes = unsafe { chunk.read_into_raw(file, ptr, cap) }
                                        .map_err(|error| {
                                            invalid(format!(
                                                "read {} at {}: {error}",
                                                path.display(),
                                                chunk.file_offset
                                            ))
                                        })?;
                                    // SAFETY: Caller guarantees every destination is live,
                                    // writable, and disjoint across chunks.
                                    unsafe {
                                        apply_chunk_cpu(
                                            chunk,
                                            bytes,
                                            peer_intervals,
                                            peer_flagged,
                                            unready_intervals,
                                            unready_flagged,
                                        );
                                    }
                                }
                                phase.advance_bytes(chunk.nbytes as u64);
                                Ok(())
                            })();
                            if let Err(error) = result {
                                cancel.store(true, Ordering::Release);
                                bounce_pool.cancel();
                                if let Some(gate) = gate {
                                    gate.close();
                                }
                                let mut slot = first_error.lock().unwrap();
                                if slot.is_none() {
                                    *slot = Some(error);
                                }
                                break;
                            }
                        }
                    })
                    .map_err(|e| e.to_string())?,
            );
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| invalid("host payload reader panicked"))?;
        }
        Ok(())
    })?;
    if let Some(error) = first_error.into_inner().unwrap() {
        return Err(error);
    }
    let peer_spans = peer_flagged
        .into_iter()
        .enumerate()
        .filter_map(|(idx, flag)| flag.into_inner().then_some(scan_spans[idx]))
        .collect();
    let unready_spans = unready_flagged
        .into_iter()
        .enumerate()
        .filter_map(|(idx, flag)| flag.into_inner().then_some(scan_spans[idx]))
        .collect();
    Ok(ScannedTables {
        peer_spans,
        unready_spans,
    })
}

/// Collect `Device` payload chunks and their runtime I/O plan before starting GPU uploads.
pub(super) fn collect_device_chunks<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    ranks: usize,
) -> Result<DeviceLoadPlan> {
    let plan = tier_io_plan(files, core, ranks, Memory::Device)?;
    let (chunks, scan_spans) = collect_tier_chunks(owner, files, core, plan, Memory::Device)?;
    Ok(DeviceLoadPlan {
        chunks,
        plan,
        scan_spans,
        unified_memory: owner.is_unified(),
    })
}

/// Load pre-collected `Device` payload chunks using double-buffered pinned staging and async GPU
/// uploads.
///
/// When `peer_intervals` or `unready_intervals` is nonempty, scans loaded 8-byte aligned payload
/// words in non-weight spans and returns the virtual-address spans whose stored bytes contain an
/// address within each interval set.
///
/// # Safety
/// The owner's mapped device allocations must be live and unused by graph execution,
/// and the owner's CUDA context must be current on the calling thread.
pub(super) unsafe fn load_device_plan(
    owner: &NativeResources,
    path: &Path,
    phase: &Phase,
    device_plan: &DeviceLoadPlan,
    peer_intervals: &[(u64, u64)],
    unready_intervals: &[(u64, u64)],
) -> Result<ScannedTables> {
    unsafe {
        load_device_plan_inner(
            &owner.driver,
            path,
            phase,
            device_plan,
            peer_intervals,
            unready_intervals,
        )
    }
}

/// Reload pre-collected `Device` payload chunks during level-2 VMM wake without re-scanning
/// pointer tables.
///
/// # Safety
/// Every target device allocation in `device_plan` must be backed and unused by graph execution,
/// and the owning CUDA context must be current on the calling thread.
pub(super) unsafe fn load_device_plan_direct(
    driver: &Driver,
    path: &Path,
    device_plan: &DeviceLoadPlan,
) -> Result<()> {
    let phase = crate::startup::StartupProgress::silent().phase("Wake reload", None);
    let _ = unsafe { load_device_plan_inner(driver, path, &phase, device_plan, &[], &[])? };
    Ok(())
}

unsafe fn load_device_plan_inner(
    driver: &Driver,
    path: &Path,
    phase: &Phase,
    device_plan: &DeviceLoadPlan,
    peer_intervals: &[(u64, u64)],
    unready_intervals: &[(u64, u64)],
) -> Result<ScannedTables> {
    phase.check_cancelled()?;
    let chunks = &device_plan.chunks;
    let plan = device_plan.plan;
    if chunks.is_empty() {
        return Ok(ScannedTables::default());
    }
    let span_count = device_plan.scan_spans.len();
    let peer_flagged: Vec<AtomicBool> = if peer_intervals.is_empty() {
        Vec::new()
    } else {
        (0..span_count).map(|_| AtomicBool::new(false)).collect()
    };
    let unready_flagged: Vec<AtomicBool> = if unready_intervals.is_empty() {
        Vec::new()
    } else {
        (0..span_count).map(|_| AtomicBool::new(false)).collect()
    };
    let chunk_size = chunks
        .iter()
        .map(|chunk| chunk.read_range().2)
        .max()
        .unwrap();
    let required_bounce_bytes = required_device_bounce_bytes(chunks, device_plan.unified_memory);
    let device_bounce_bytes = effective_device_bounce_bytes(
        plan,
        chunk_size,
        required_bounce_bytes,
        device_plan.unified_memory,
    );
    let unified_bounce_bytes = if device_plan.unified_memory {
        device_bounce_bytes
    } else {
        0
    };
    let count = device_staging_slots(plan, chunks.len(), chunk_size, unified_bounce_bytes);
    let readers = plan.readers.min(count).max(1);
    // SAFETY: The owning context is current throughout loading and cleanup.
    let staging = unsafe { Staging::new(driver, count, chunk_size, device_bounce_bytes)? };
    let buffers: Vec<_> = staging
        .buffers
        .iter()
        .map(|buffer| *buffer as usize)
        .collect();
    thread::scope(|scope| -> Result<()> {
        let (work, available) = mpsc::sync_channel::<(usize, usize)>(count);
        let available = Arc::new(Mutex::new(available));
        let (ready, finished) = mpsc::sync_channel(count);
        for index in 0..readers {
            let (available, chunks, buffers, ready, path, peer_flagged, unready_flagged) = (
                available.clone(),
                chunks,
                &buffers,
                ready.clone(),
                path.to_path_buf(),
                &peer_flagged,
                &unready_flagged,
            );
            thread::Builder::new()
                .name(format!("flare-reader-{index}"))
                .spawn_scoped(scope, move || {
                    // Each reader thread holds at most one O_DIRECT descriptor at a time,
                    // reopened from the already-pinned handle without pathname lookup.
                    let mut direct: Option<(usize, File)> = None;
                    loop {
                        let Ok((slot, index)) = available.lock().unwrap().recv() else {
                            break;
                        };
                        let chunk = &chunks[index];
                        let result = (|| -> Result<()> {
                            phase.check_cancelled()?;
                            let key = Arc::as_ptr(&chunk.file) as usize;
                            if !matches!(direct, Some((cached, _)) if cached == key) {
                                direct = None;
                                let reopened =
                                    crate::os::direct_reopen(&chunk.file).map_err(|error| {
                                        invalid(format!(
                                            "open core payload for direct I/O: {error}"
                                        ))
                                    })?;
                                direct = Some((key, reopened));
                            }
                            let file = &direct.as_ref().unwrap().1;
                            let (_, _, nbytes) = chunk.read_range();
                            // SAFETY: A slot has one reader and is returned only after its
                            // upload event completes; `buffers[slot]` owns at least `nbytes`
                            // pinned writable bytes.
                            let bytes = unsafe {
                                chunk.read_into_raw(file, buffers[slot] as *mut u8, nbytes)
                            }
                            .map_err(|error| {
                                invalid(format!(
                                    "read {} at {}: {error}",
                                    path.display(),
                                    chunk.file_offset
                                ))
                            })?;
                            if !peer_intervals.is_empty() || !unready_intervals.is_empty() {
                                // SAFETY: All `load_device_plan` chunks target `Memory::Device`,
                                // so `apply_chunk_cpu` performs only interval scanning.
                                unsafe {
                                    apply_chunk_cpu(
                                        chunk,
                                        bytes,
                                        peer_intervals,
                                        peer_flagged,
                                        unready_intervals,
                                        unready_flagged,
                                    );
                                }
                            }
                            Ok(())
                        })();
                        if ready.send((slot, index, result)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
        }
        drop(ready);
        let mut next = 0;
        for slot in 0..count {
            work.send((slot, next)).map_err(|e| e.to_string())?;
            next += 1;
        }
        let mut inflight = VecDeque::new();
        let mut completed = 0;
        while completed < chunks.len() {
            phase.check_cancelled()?;
            let read = match finished.try_recv() {
                Ok(read) => Some(read),
                Err(mpsc::TryRecvError::Empty) if !inflight.is_empty() => None,
                Err(mpsc::TryRecvError::Empty) => Some(finished.recv().map_err(|e| e.to_string())?),
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(invalid("payload readers stopped"));
                }
            };
            let (slot, index) = if let Some((slot, index, result)) = read {
                result?;
                let chunk = &chunks[index];
                match &chunk.target {
                    ChunkTarget::Contiguous {
                        destination,
                        memory: Memory::Device,
                        ..
                    } => {
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains the destination.
                        unsafe {
                            driver.check(
                                "cuMemcpyHtoDAsync_v2",
                                (driver.upload_async)(
                                    *destination,
                                    staging.buffers[slot].byte_add(chunk.read_range().1),
                                    chunk.nbytes,
                                    staging.stream,
                                ),
                            )?;
                            driver.check(
                                "cuEventRecord",
                                (driver.event_record)(staging.events[slot], staging.stream),
                            )?;
                        }
                        inflight.push_back((slot, index));
                        continue;
                    }
                    ChunkTarget::Strided {
                        record_stride,
                        record_count,
                        fields,
                    } if fields.iter().any(|field| matches!(field.memory, Memory::Device)) => {
                        let skip = chunk.read_range().1;
                        let (needed_bounce, whole_bounce) = chunk_device_bounce_bytes(
                            chunk.nbytes,
                            *record_stride,
                            *record_count,
                            fields,
                            device_plan.unified_memory,
                        );
                        let can_bounce = needed_bounce > 0
                            && staging.device_bounce != 0
                            && staging.device_bounce_len >= needed_bounce;
                        // SAFETY: This slot remains unavailable to readers until its
                        // event has completed; the owner retains every destination allocation;
                        // `staging.device_bounce` is used strictly in stream order on
                        // `staging.stream` and outlives the stream drain in `Staging::drop`.
                        unsafe {
                            let host_chunk = staging.buffers[slot].byte_add(skip).cast_const();
                            if can_bounce && whole_bounce {
                                driver.check(
                                    "cuMemcpyHtoDAsync_v2",
                                    (driver.upload_async)(
                                        staging.device_bounce,
                                        host_chunk,
                                        chunk.nbytes,
                                        staging.stream,
                                    ),
                                )?;
                                for field in fields {
                                    if !matches!(field.memory, Memory::Device) {
                                        continue;
                                    }
                                    upload_strided_field(
                                        driver,
                                        staging.stream,
                                        CopySource::Device(staging.device_bounce),
                                        *record_stride,
                                        *record_count,
                                        field,
                                    )?;
                                }
                            } else {
                                for field in fields {
                                    if !matches!(field.memory, Memory::Device) {
                                        continue;
                                    }
                                    if can_bounce
                                        && field_has_narrow_2d_copy(
                                            *record_count,
                                            field,
                                            device_plan.unified_memory,
                                        )
                                    {
                                        upload_narrow_strided_field_via_bounce(
                                            driver,
                                            staging.stream,
                                            host_chunk,
                                            staging.device_bounce,
                                            *record_stride,
                                            *record_count,
                                            field,
                                        )?;
                                    } else {
                                        upload_strided_field(
                                            driver,
                                            staging.stream,
                                            CopySource::Host(host_chunk),
                                            *record_stride,
                                            *record_count,
                                            field,
                                        )?;
                                    }
                                }
                            }
                            driver.check(
                                "cuEventRecord",
                                (driver.event_record)(staging.events[slot], staging.stream),
                            )?;
                        }
                        inflight.push_back((slot, index));
                        continue;
                    }
                    ChunkTarget::Contiguous { .. } | ChunkTarget::Strided { .. } => {}
                }
                (slot, index)
            } else {
                let (slot, index) = inflight.pop_front().unwrap();
                // SAFETY: Each event follows the upload that owns this slot.
                unsafe {
                    driver.check(
                        "cuEventSynchronize",
                        (driver.event_sync)(staging.events[slot]),
                    )?;
                }
                (slot, index)
            };
            completed += 1;
            phase.advance_bytes(chunks[index].nbytes as u64);
            if next < chunks.len() {
                work.send((slot, next)).map_err(|e| e.to_string())?;
                next += 1;
            }
        }
        drop(work);
        Ok(())
    })?;
    let mut tables = ScannedTables::default();
    for (span_index, flag) in peer_flagged.into_iter().enumerate() {
        if flag.into_inner() {
            tables.peer_spans.push(device_plan.scan_spans[span_index]);
        }
    }
    for (span_index, flag) in unready_flagged.into_iter().enumerate() {
        if flag.into_inner() {
            tables
                .unready_spans
                .push(device_plan.scan_spans[span_index]);
        }
    }
    Ok(tables)
}

/// The owner's mapped allocations must be live and unused by graph execution.
pub(super) unsafe fn load<F: Files>(
    owner: &NativeResources,
    files: &F,
    core: &Core,
    phase: &Phase,
    ranks: usize,
    peer_intervals: &[(u64, u64)],
    unready_intervals: &[(u64, u64)],
) -> Result<ScannedTables> {
    let device_plan = collect_device_chunks(owner, files, core, ranks)?;
    let host_plan = collect_mapped_host_chunks(owner, files, core, ranks, None)?;
    let total_bytes = device_plan.planned_bytes() + host_plan.planned_bytes();
    if total_bytes > 0 {
        phase.set_total(Some(total_bytes));
    }
    let mut tables = unsafe {
        load_device_plan(
            owner,
            files.path(),
            phase,
            &device_plan,
            peer_intervals,
            unready_intervals,
        )?
    };
    let cancel = AtomicBool::new(false);
    let host_scanned = unsafe {
        load_mapped_host_chunks_with_unready(
            &host_plan.chunks,
            files.path(),
            phase,
            host_plan.readers,
            host_plan.scratch_slots,
            &cancel,
            None,
            peer_intervals,
            unready_intervals,
            &host_plan.scan_spans,
        )?
    };
    tables.peer_spans.extend(host_scanned.peer_spans);
    tables.unready_spans.extend(host_scanned.unready_spans);
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::startup::StartupProgress;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};

    #[repr(align(4096))]
    struct Aligned([u8; 3 * BLOCK]);

    #[test]
    fn direct_reads_preserve_unaligned_payloads_and_accept_partial_final_blocks() {
        let path = std::env::temp_dir().join(format!("helios-direct-read-{}", std::process::id()));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let reader = crate::os::direct_file(&path, false).unwrap();
        std::fs::remove_file(path).unwrap();
        let payload: Vec<_> = (0..BLOCK + 37).map(|i| (i % 251) as u8).collect();
        for offset in [0, 7, BLOCK as u64 - 1, BLOCK as u64, (1u64 << 32) + 7] {
            file.set_len(0).unwrap();
            file.seek(SeekFrom::Start(offset)).unwrap();
            file.write_all(&payload).unwrap();
            let chunk = Chunk {
                file: Arc::new(reader.try_clone().unwrap()),
                file_offset: offset,
                nbytes: payload.len(),
                target: ChunkTarget::Contiguous {
                    destination: 0,
                    memory: Memory::Device,
                    scan_span: None,
                    alloc_offset: 0,
                },
            };
            let mut buffer = Aligned([0xa5; 3 * BLOCK]);
            assert_eq!(chunk.read(&reader, &mut buffer.0).unwrap(), payload);
            file.set_len(offset + payload.len() as u64 - 1).unwrap();
            assert_eq!(
                chunk.read(&reader, &mut buffer.0).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
        }
    }

    #[test]
    fn strided_initializer_scatters_records_into_device_and_host_allocations() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{
            Allocation, Context, StridedField, StridedInitializer,
        };
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct SingleFile {
            path: PathBuf,
            payload: PayloadFile,
        }
        impl Files for SingleFile {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                core.resources
                    .get(key)
                    .ok_or_else(|| invalid(format!("missing resource {key}")))
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                Ok((&self.payload, self.payload.start + span.offset))
            }
            fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn path(&self) -> &std::path::Path {
                &self.path
            }
            fn source_index(&self, _span: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _span: &wire::Span) -> Result<PathBuf> {
                Ok(self.path.clone())
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _core: &Core) -> Result<()> {
                Ok(())
            }
            fn resource_reader<'a>(
                &'a self,
                _core: &Core,
                _key: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
        }

        // Build a synthetic file containing:
        // 1) 4 KiB leading header
        // 2) 5 small slabs (each 44 KiB = 32 KiB f0 + 8 KiB f1 + 2 KiB f2 + 2 KiB 0xEE tail pad)
        // 3) 1 oversized slab (> MAX_STRIDED_WHOLE_RECORD: 16 MiB + 4 KiB stride) with 8 KiB f3
        //    to exercise the large-record field-chunk fallback.
        let small_stride = 44 * 1024usize;
        let small_count = 5usize;
        let f0_len = 32 * 1024usize;
        let f1_len = 8 * 1024usize;
        let f2_len = 2 * 1024usize;
        let small_offset = 4096usize;
        let large_offset = small_offset + small_stride * small_count;
        let large_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let f3_len = 8 * 1024usize;
        let total_len = large_offset + large_stride;

        let mut blob = vec![0xEEu8; total_len];
        for r in 0..small_count {
            let base = small_offset + r * small_stride;
            for i in 0..f0_len {
                blob[base + i] = ((r * 37 + i * 3 + 1) & 0xff) as u8;
            }
            for i in 0..f1_len {
                blob[base + f0_len + i] = ((r * 53 + i * 5 + 2) & 0xff) as u8;
            }
            for i in 0..f2_len {
                blob[base + f0_len + f1_len + i] = ((r * 71 + i * 7 + 3) & 0xff) as u8;
            }
        }
        for i in 0..f3_len {
            blob[large_offset + 4096 + i] = ((i * 11 + 9) & 0xff) as u8;
        }

        let path = std::env::temp_dir().join(format!(
            "helios-strided-load-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let file = File::open(&path).unwrap();
        let files = SingleFile {
            path: path.clone(),
            payload: PayloadFile::new(Arc::new(file), 0, total_len as u64),
        };

        let driver = Driver::load().unwrap();
        let (major, minor) = unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut dev = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut dev, 0)).unwrap();
            let mut maj = 0;
            let mut min = 0;
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut maj, 75, dev))
                .unwrap();
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut min, 76, dev))
                .unwrap();
            (maj, min)
        };

        // Allocate w0 (Device: 5 * f0_len + 256 leading gap), w1 (Device: 5 * f1_len + f3_len),
        // and h2 (MappedHost: 4 KiB-aligned containing 5 * f2_len).
        let w0_gap = 256usize;
        let w0_bytes = w0_gap + small_count * f0_len;
        let w1_bytes = small_count * f1_len + f3_len;
        let h2_bytes = (small_count * f2_len).next_multiple_of(4096);

        let mut resources = HashMap::new();
        resources.insert(
            "strided/0".to_string(),
            wire::Span {
                filename: String::new(),
                offset: small_offset as u64,
                nbytes: (small_stride * small_count) as u64,
            },
        );
        resources.insert(
            "strided/1".to_string(),
            wire::Span {
                filename: String::new(),
                offset: large_offset as u64,
                nbytes: large_stride as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "w0".into(),
                    nbytes: w0_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w1".into(),
                    nbytes: w1_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "h2".into(),
                    nbytes: h2_bytes,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/0".into(),
                    offset: 0,
                    record_stride: small_stride,
                    record_count: small_count,
                    is_weight_payload: false,
                    fields: vec![
                        StridedField {
                            allocation: "w0".into(),
                            destination_offset: w0_gap,
                            destination_stride: f0_len,
                            source_offset: 0,
                            nbytes: f0_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "w1".into(),
                            destination_offset: 0,
                            destination_stride: f1_len,
                            source_offset: f0_len,
                            nbytes: f1_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "h2".into(),
                            destination_offset: 0,
                            destination_stride: f2_len,
                            source_offset: f0_len + f1_len,
                            nbytes: f2_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/1".into(),
                    offset: 0,
                    record_stride: large_stride,
                    record_count: 1,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "w1".into(),
                        destination_offset: small_count * f1_len,
                        destination_stride: f3_len,
                        source_offset: 4096,
                        nbytes: f3_len,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![super::super::format::Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("Load strided test", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, 1, &[], &[]).unwrap();
            let mut got_w0 = vec![0x5Au8; w0_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w0.as_mut_ptr().cast(),
                        owner.allocations["w0"].address,
                        w0_bytes,
                    ),
                )
                .unwrap();
            // Leading gap was zero-filled because w0 was not 100% covered by initializers.
            assert!(got_w0[..w0_gap].iter().all(|&b| b == 0));
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride..][..f0_len];
                assert_eq!(&got_w0[w0_gap + r * f0_len..][..f0_len], expected);
            }

            let mut got_w1 = vec![0x5Au8; w1_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w1.as_mut_ptr().cast(),
                        owner.allocations["w1"].address,
                        w1_bytes,
                    ),
                )
                .unwrap();
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len..][..f1_len];
                assert_eq!(&got_w1[r * f1_len..][..f1_len], expected);
            }
            assert_eq!(
                &got_w1[small_count * f1_len..][..f3_len],
                &blob[large_offset + 4096..][..f3_len]
            );

            let got_h2 = std::slice::from_raw_parts(
                owner.allocations["h2"].address as *const u8,
                h2_bytes,
            );
            for r in 0..small_count {
                let expected = &blob[small_offset + r * small_stride + f0_len + f1_len..][..f2_len];
                assert_eq!(&got_h2[r * f2_len..][..f2_len], expected);
            }
            assert!(got_h2[small_count * f2_len..].iter().all(|&b| b == 0));
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn strided_2d_and_3d_interleaved_shards_load_exact_bytes_into_mapped_host() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;
        use std::path::PathBuf;

        struct PageAlignedBuf {
            storage: Vec<u8>,
            offset: usize,
            len: usize,
        }
        impl PageAlignedBuf {
            fn zeroed(len: usize) -> Self {
                assert_eq!(len % BLOCK, 0);
                let storage = vec![0u8; len + BLOCK];
                let raw = storage.as_ptr() as usize;
                let aligned = (raw + BLOCK - 1) & !(BLOCK - 1);
                Self {
                    storage,
                    offset: aligned - raw,
                    len,
                }
            }
            fn addr(&mut self) -> u64 {
                // SAFETY: `offset + len <= storage.len()`.
                unsafe { self.storage.as_mut_ptr().add(self.offset) as u64 }
            }
            fn as_slice(&self) -> &[u8] {
                &self.storage[self.offset..self.offset + self.len]
            }
        }

        struct MultiFiles {
            root: PathBuf,
            payloads: HashMap<String, PayloadFile>,
        }
        impl Files for MultiFiles {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                core.resources
                    .get(key)
                    .ok_or_else(|| invalid(format!("missing resource {key}")))
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                let payload = self
                    .payloads
                    .get(&span.filename)
                    .ok_or_else(|| invalid(format!("missing payload {}", span.filename)))?;
                Ok((payload, payload.start + span.offset))
            }
            fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn path(&self) -> &std::path::Path {
                &self.root
            }
            fn source_index(&self, _span: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _span: &wire::Span) -> Result<PathBuf> {
                Ok(self.root.clone())
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _core: &Core) -> Result<()> {
                Ok(())
            }
            fn resource_reader<'a>(
                &'a self,
                _core: &Core,
                _key: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
        }

        let pid = std::process::id();
        let path_2d = std::env::temp_dir().join(format!("helios-strided-cpu-2d-{pid}.bin"));
        let path_s0 = std::env::temp_dir().join(format!("helios-strided-cpu-s0-{pid}.bin"));
        let path_s1 = std::env::temp_dir().join(format!("helios-strided-cpu-s1-{pid}.bin"));
        let path_big = std::env::temp_dir().join(format!("helios-strided-cpu-big-{pid}.bin"));

        // 1) 2D strided payload: 4 records of 96 bytes (32-byte field A + 16-byte gap + 48-byte field B).
        let mut blob_2d = vec![0xAAu8; 4 * 96];
        for r in 0..4 {
            for i in 0..32 {
                blob_2d[r * 96 + i] = ((r * 19 + i + 1) & 0xff) as u8;
            }
            for i in 0..48 {
                blob_2d[r * 96 + 48 + i] = ((r * 29 + i + 7) & 0xff) as u8;
            }
        }
        std::fs::write(&path_2d, &blob_2d).unwrap();

        // 2) Two 3D interleaved column shards populating [4 experts, 8 rows, 64 bytes/row].
        //    Each shard stores 4 records of 8 rows * 32 bytes/row = 256 bytes/record.
        let mut blob_s0 = vec![0u8; 4 * 256];
        let mut blob_s1 = vec![0u8; 4 * 256];
        for e in 0..4 {
            for row in 0..8 {
                for b in 0..32 {
                    blob_s0[e * 256 + row * 32 + b] = ((e * 41 + row * 13 + b + 3) & 0xff) as u8;
                    blob_s1[e * 256 + row * 32 + b] =
                        ((e * 59 + row * 17 + b + 129) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path_s0, &blob_s0).unwrap();
        std::fs::write(&path_s1, &blob_s1).unwrap();

        // 3) Oversized 3D record (> MAX_STRIDED_WHOLE_RECORD) with trailing inner-stride gap
        //    so `inner_count * inner_source_stride > record_stride` on the final inner row.
        //    1 record of stride 16 MiB + 4 KiB; field at source_offset 0 has 6 inner rows of
        //    32 bytes at inner_source_stride 64 (last row ends at 5 * 64 + 32 = 352 <= stride).
        let big_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let big_src_off = big_stride - (5 * 64 + 32);
        let mut blob_big = vec![0xCCu8; big_stride];
        for inner in 0..6 {
            for b in 0..32 {
                blob_big[big_src_off + inner * 64 + b] = ((inner * 31 + b + 5) & 0xff) as u8;
            }
        }
        std::fs::write(&path_big, &blob_big).unwrap();

        let mut payloads = HashMap::new();
        for (name, path, len) in [
            ("2d.bin", &path_2d, blob_2d.len()),
            ("s0.bin", &path_s0, blob_s0.len()),
            ("s1.bin", &path_s1, blob_s1.len()),
            ("big.bin", &path_big, blob_big.len()),
        ] {
            let file = Arc::new(File::open(path).unwrap());
            payloads.insert(name.to_string(), PayloadFile::new(file, 0, len as u64));
        }
        let files = MultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let mut buf_2d_a = PageAlignedBuf::zeroed(4096);
        let mut buf_2d_b = PageAlignedBuf::zeroed(4096);
        let mut buf_3d = PageAlignedBuf::zeroed(4096);
        let mut buf_big = PageAlignedBuf::zeroed(4096);

        let addr_2d_a = buf_2d_a.addr();
        let addr_2d_b = buf_2d_b.addr();
        let addr_3d = buf_3d.addr();
        let addr_big = buf_big.addr();

        let mut resources = HashMap::new();
        resources.insert(
            "strided/2d".into(),
            wire::Span {
                filename: "2d.bin".into(),
                offset: 0,
                nbytes: blob_2d.len() as u64,
            },
        );
        resources.insert(
            "strided/s0".into(),
            wire::Span {
                filename: "s0.bin".into(),
                offset: 0,
                nbytes: blob_s0.len() as u64,
            },
        );
        resources.insert(
            "strided/s1".into(),
            wire::Span {
                filename: "s1.bin".into(),
                offset: 0,
                nbytes: blob_s1.len() as u64,
            },
        );
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: 0,
                nbytes: blob_big.len() as u64,
            },
        );

        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "h2d_a".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_2d_a),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "h2d_b".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_2d_b),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "h3d".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_3d),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "hbig".into(),
                    nbytes: 4096,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_big),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/2d".into(),
                    offset: 0,
                    record_stride: 96,
                    record_count: 4,
                    is_weight_payload: false,
                    fields: vec![
                        StridedField {
                            allocation: "h2d_a".into(),
                            destination_offset: 64,
                            destination_stride: 32,
                            source_offset: 0,
                            nbytes: 32,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "h2d_b".into(),
                            destination_offset: 0,
                            destination_stride: 64,
                            source_offset: 48,
                            nbytes: 48,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/s0".into(),
                    offset: 0,
                    record_stride: 256,
                    record_count: 4,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "h3d".into(),
                        destination_offset: 0,
                        destination_stride: 512,
                        source_offset: 0,
                        nbytes: 32,
                        inner_count: 8,
                        inner_source_stride: 32,
                        inner_destination_stride: 64,
                    }],
                },
                StridedInitializer {
                    resource: "strided/s1".into(),
                    offset: 0,
                    record_stride: 256,
                    record_count: 4,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "h3d".into(),
                        destination_offset: 32,
                        destination_stride: 512,
                        source_offset: 0,
                        nbytes: 32,
                        inner_count: 8,
                        inner_source_stride: 32,
                        inner_destination_stride: 64,
                    }],
                },
                StridedInitializer {
                    resource: "strided/big".into(),
                    offset: 0,
                    record_stride: big_stride,
                    record_count: 1,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "hbig".into(),
                        destination_offset: 128,
                        destination_stride: 6 * 128,
                        source_offset: big_src_off,
                        nbytes: 32,
                        inner_count: 6,
                        inner_source_stride: 64,
                        inner_destination_stride: 128,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();
        assert_eq!(core.strided_destination_bytes("h3d"), 2048);

        let addrs: HashMap<&str, u64> = [
            ("h2d_a", addr_2d_a),
            ("h2d_b", addr_2d_b),
            ("h3d", addr_3d),
            ("hbig", addr_big),
        ]
        .into_iter()
        .collect();
        let chunk_bytes = 4 << 20;
        let chunks = collect_tier_chunks_for_addresses(
            |name| addrs[name],
            &files,
            &core,
            chunk_bytes,
            Memory::MappedHost,
        )
        .unwrap();
        // Strip-mined oversized record stays within chunk_bytes rather than reading the 16 MiB slab.
        assert!(chunks.iter().all(|c| c.nbytes <= chunk_bytes));

        let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        let max_buf = chunks.iter().map(|c| c.read_range().2).max().unwrap();
        let mut scratch = vec![0u8; max_buf];
        for chunk in &chunks {
            let bytes = chunk.read(&chunk.file, &mut scratch).unwrap();
            unsafe {
                apply_chunk_cpu(chunk, bytes, &[], &peer_flagged, &[], &[]);
            }
        }

        // Verify 2D scatter output.
        let got_a = buf_2d_a.as_slice();
        assert!(got_a[..64].iter().all(|&b| b == 0));
        for r in 0..4 {
            assert_eq!(&got_a[64 + r * 32..][..32], &blob_2d[r * 96..][..32]);
        }
        let got_b = buf_2d_b.as_slice();
        for r in 0..4 {
            assert_eq!(&got_b[r * 64..][..48], &blob_2d[r * 96 + 48..][..48]);
            assert!(got_b[r * 64 + 48..][..16].iter().all(|&b| b == 0));
        }

        // Verify 3D interleaved column-sharded output: [4 experts, 8 rows, 64 bytes/row].
        let got_3d = buf_3d.as_slice();
        for e in 0..4 {
            for row in 0..8 {
                let row_dst = e * 512 + row * 64;
                assert_eq!(
                    &got_3d[row_dst..row_dst + 32],
                    &blob_s0[e * 256 + row * 32..][..32]
                );
                assert_eq!(
                    &got_3d[row_dst + 32..row_dst + 64],
                    &blob_s1[e * 256 + row * 32..][..32]
                );
            }
        }
        assert!(got_3d[2048..].iter().all(|&b| b == 0));

        // Verify strip-mined oversized 3D record output.
        let got_big = buf_big.as_slice();
        assert!(got_big[..128].iter().all(|&b| b == 0));
        for inner in 0..6 {
            let dst = 128 + inner * 128;
            assert_eq!(
                &got_big[dst..dst + 32],
                &blob_big[big_src_off + inner * 64..][..32]
            );
            assert!(got_big[dst + 32..dst + 128].iter().all(|&b| b == 0));
        }

        // Verify Copy2D descriptor construction invariants.
        let copy = strided_copy_2d(
            CopySource::Host(0x1000 as *const std::ffi::c_void),
            64,
            0x2000,
            128,
            32,
            8,
        );
        assert_eq!(copy.src_memory_type, CU_MEMORYTYPE_HOST);
        assert_eq!(copy.dst_memory_type, CU_MEMORYTYPE_DEVICE);
        assert_eq!(copy.src_x_in_bytes, 0);
        assert_eq!(copy.src_y, 0);
        assert_eq!(copy.dst_x_in_bytes, 0);
        assert_eq!(copy.dst_y, 0);
        assert_eq!(copy.src_pitch, 64);
        assert_eq!(copy.dst_pitch, 128);
        assert_eq!(copy.width_in_bytes, 32);
        assert_eq!(copy.height, 8);

        for path in [path_2d, path_s0, path_s1, path_big] {
            let _ = std::fs::remove_file(path);
        }
    }

    struct TempFileGuard(Vec<std::path::PathBuf>);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            for path in &self.0 {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    struct TestMultiFiles {
        root: std::path::PathBuf,
        payloads: std::collections::HashMap<String, PayloadFile>,
    }

    impl Files for TestMultiFiles {
        fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
            core.resources
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
            let payload = self
                .payloads
                .get(&span.filename)
                .ok_or_else(|| invalid(format!("missing payload {}", span.filename)))?;
            Ok((payload, payload.start + span.offset))
        }
        fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
            unreachable!()
        }
        fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
            unreachable!()
        }
        fn path(&self) -> &std::path::Path {
            &self.root
        }
        fn source_index(&self, _span: &wire::Span) -> Result<usize> {
            Ok(0)
        }
        fn asset_path(&self, _span: &wire::Span) -> Result<std::path::PathBuf> {
            Ok(self.root.clone())
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<Arc<File>>> {
            Ok(vec![])
        }
        fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &Core) -> Result<()> {
            Ok(())
        }
        fn resource_reader<'a>(
            &'a self,
            _core: &Core,
            _key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            unreachable!()
        }
    }

    fn cuda_driver_arch() -> (i32, i32) {
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut dev = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut dev, 0)).unwrap();
            let mut maj = 0;
            let mut min = 0;
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut maj, 75, dev))
                .unwrap();
            driver
                .check("cuDeviceGetAttribute", (driver.device_attribute)(&mut min, 76, dev))
                .unwrap();
            (maj, min)
        }
    }

    #[test]
    fn io_plan_double_buffers_and_respects_memory_and_rank_bounds() {
        let big = choose_io_plan(1, 72, 1 << 20, Some(512 << 30), 240 << 30, true);
        assert_eq!(big.chunk_bytes, 8 << 20);
        assert_eq!(big.readers, 8);
        assert_eq!(big.slots, 15); // 128 MiB cap / (8 MiB + 8 KiB) = 15

        let tp4 = choose_io_plan(4, 32, 1 << 20, Some(128 << 30), 60 << 30, true);
        assert_eq!(tp4.chunk_bytes, 2 << 20);
        assert_eq!(tp4.readers, 8);
        assert!(tp4.slots >= 8 && tp4.slots <= 16);

        let tight = choose_io_plan(1, 16, 0, Some(1 << 30), 10 << 30, true);
        assert!(tight.chunk_bytes <= (8 << 20));
        assert_eq!(tight.slots, 2);
        assert!(tight.slots * (tight.chunk_bytes + 2 * BLOCK) <= MIN_STAGING_BYTES);

        let host_only = choose_io_plan(1, 72, 1 << 20, Some(512 << 30), 300 << 30, false);
        assert_eq!(host_only.slots, 0);
        assert_eq!(host_only.readers, 8);

        let tiny = choose_io_plan(1, 16, 0, Some(64 << 30), 12 * 1024, true);
        assert_eq!(tiny.chunk_bytes, 12 * 1024);
    }

    #[test]
    fn io_plan_never_exceeds_process_wide_staging_cap_across_ranks() {
        for ranks in [1usize, 4, 8, 16] {
            for optimal_io in [0usize, 1 << 20, 3 << 20, 4 << 20, 8 << 20] {
                for ram in [Some(1u64 << 30), Some(16u64 << 30), Some(512u64 << 30), None] {
                    let plan = choose_io_plan(ranks, 64, optimal_io, ram, 64 << 30, true);
                    let expected_budget = ram
                        .map(|r| ((r / 200) as usize).clamp(MIN_STAGING_BYTES, MAX_STAGING_BYTES))
                        .unwrap_or(MAX_STAGING_BYTES);
                    let total_staging = ranks * plan.slots * (plan.chunk_bytes + 2 * BLOCK);
                    assert!(
                        total_staging <= MAX_STAGING_BYTES && total_staging <= expected_budget,
                        "ranks={ranks} optimal_io={optimal_io} ram={ram:?} plan={plan:?} total={total_staging} budget={expected_budget}"
                    );
                    assert!(plan.slots >= 1);
                    assert_eq!(plan.chunk_bytes % BLOCK, 0);
                    if optimal_io >= BLOCK && optimal_io <= MAX_CHUNK && optimal_io % BLOCK == 0 {
                        let per_rank_budget = expected_budget / ranks;
                        if max_chunk_for_budget(per_rank_budget) >= optimal_io {
                            assert_eq!(
                                plan.chunk_bytes % optimal_io,
                                0,
                                "ranks={ranks} optimal_io={optimal_io} ram={ram:?} plan={plan:?}"
                            );
                        }
                    }
                }
            }
        }
        // 1 rank, 1 GiB RAM -> 16 MiB budget with 1 MiB device hint yields two 7 MiB slots.
        let hinted = choose_io_plan(1, 64, 1 << 20, Some(1u64 << 30), 64 << 30, true);
        assert_eq!(hinted.chunk_bytes, 7 << 20);
        assert_eq!(hinted.slots, 2);
    }

    #[test]
    fn strided_3d_cpu_strip_mining_covers_multi_batch_multi_record_wide_stride_and_wide_field_at_4_ranks() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let chunk_bytes = 1usize << 20;

        let record_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let record_count = 2usize;
        let total_len = record_stride * record_count;

        // Three distinct oversized-record fields inside the same 2-record slab:
        //  A) Batched inner strip-mining (`inner_count > inners_per_chunk`, `first_inner > 0`):
        //     inner_count = 10, inner_source_stride = 384 KiB (<= 1 MiB -> inners_per_chunk = 2 -> 5 batches/record),
        //     nbytes = 4 KiB. Spans 10 * 384 KiB = 3.75 MiB per record at source_offset 0.
        let a_src_off = 0usize;
        let a_inner_count = 10usize;
        let a_inner_src_stride = 384 * 1024usize;
        let a_nbytes = 4096usize;
        let a_inner_dst_stride = 8192usize;
        let a_dst_stride = a_inner_count * a_inner_dst_stride;

        //  B) Wide inner stride fallback (`inner_source_stride > chunk_bytes`, `nbytes <= chunk_bytes`):
        //     inner_count = 3, inner_source_stride = 1.5 MiB (> 1 MiB), nbytes = 8 KiB.
        //     At source_offset = 4 MiB -> ends at 4 MiB + 3 MiB + 8 KiB < 8 MiB.
        let b_src_off = 4 << 20;
        let b_inner_count = 3usize;
        let b_inner_src_stride = (3 << 19) + 4096; // 1.5 MiB + 4 KiB > 1 MiB
        let b_nbytes = 8192usize;
        let b_inner_dst_stride = 16384usize;
        let b_dst_stride = b_inner_count * b_inner_dst_stride;

        //  C) Wide field fallback (`field.nbytes > chunk_bytes`):
        //     inner_count = 2, nbytes = 1.5 MiB + 4 KiB (> 1 MiB), inner_source_stride = 2 MiB.
        //     At source_offset = 10 MiB -> ends at 10 MiB + 2 MiB + 1.5 MiB + 4 KiB < 14 MiB.
        let c_src_off = 10 << 20;
        let c_inner_count = 2usize;
        let c_nbytes = (3 << 19) + 4096;
        let c_inner_src_stride = 2 << 20;
        let c_inner_dst_stride = c_nbytes + 4096;
        let c_dst_stride = c_inner_count * c_inner_dst_stride;

        let mut blob = vec![0xD5u8; total_len];
        for r in 0..record_count {
            let rec = r * record_stride;
            for i in 0..a_inner_count {
                let start = rec + a_src_off + i * a_inner_src_stride;
                for k in 0..a_nbytes {
                    blob[start + k] = ((r * 73 + i * 19 + (k % 251) + 1) & 0xff) as u8;
                }
            }
            for i in 0..b_inner_count {
                let start = rec + b_src_off + i * b_inner_src_stride;
                for k in 0..b_nbytes {
                    blob[start + k] = ((r * 89 + i * 29 + (k % 241) + 2) & 0xff) as u8;
                }
            }
            for i in 0..c_inner_count {
                let start = rec + c_src_off + i * c_inner_src_stride;
                for k in 0..c_nbytes {
                    blob[start + k] = ((r * 97 + i * 43 + (k / 1024) + (k % 199) + 3) & 0xff) as u8;
                }
            }
        }

        let path = std::env::temp_dir().join(format!(
            "helios-strided-cpu-stripmine-4r-{}.bin",
            std::process::id()
        ));
        let _guard = TempFileGuard(vec![path.clone()]);
        std::fs::write(&path, &blob).unwrap();
        let file = Arc::new(File::open(&path).unwrap());

        let mut payloads = HashMap::new();
        payloads.insert(
            "big.bin".to_owned(),
            PayloadFile::new(file, 0, total_len as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        struct PageAlignedBuf {
            storage: Vec<u8>,
            offset: usize,
            len: usize,
        }
        impl PageAlignedBuf {
            fn zeroed(len: usize) -> Self {
                assert_eq!(len % BLOCK, 0);
                let storage = vec![0u8; len + BLOCK];
                let raw = storage.as_ptr() as usize;
                let aligned = (raw + BLOCK - 1) & !(BLOCK - 1);
                Self {
                    storage,
                    offset: aligned - raw,
                    len,
                }
            }
            fn addr(&mut self) -> u64 {
                unsafe { self.storage.as_mut_ptr().add(self.offset) as u64 }
            }
            fn len(&self) -> usize {
                self.len
            }
            fn as_slice(&self) -> &[u8] {
                &self.storage[self.offset..self.offset + self.len]
            }
        }

        let mut dst_a = PageAlignedBuf::zeroed(4096 + record_count * a_dst_stride);
        let mut dst_b = PageAlignedBuf::zeroed(4096 + record_count * b_dst_stride);
        let mut dst_c = PageAlignedBuf::zeroed(4096 + record_count * c_dst_stride);
        let addr_a = dst_a.addr();
        let addr_b = dst_b.addr();
        let addr_c = dst_c.addr();

        let mut resources = HashMap::new();
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: 0,
                nbytes: total_len as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "a".into(),
                    nbytes: dst_a.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_a),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "b".into(),
                    nbytes: dst_b.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_b),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
                Allocation {
                    name: "c".into(),
                    nbytes: dst_c.len(),
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(addr_c),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/big".into(),
                offset: 0,
                record_stride,
                record_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "a".into(),
                        destination_offset: 4096,
                        destination_stride: a_dst_stride,
                        source_offset: a_src_off,
                        nbytes: a_nbytes,
                        inner_count: a_inner_count,
                        inner_source_stride: a_inner_src_stride,
                        inner_destination_stride: a_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "b".into(),
                        destination_offset: 4096,
                        destination_stride: b_dst_stride,
                        source_offset: b_src_off,
                        nbytes: b_nbytes,
                        inner_count: b_inner_count,
                        inner_source_stride: b_inner_src_stride,
                        inner_destination_stride: b_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "c".into(),
                        destination_offset: 4096,
                        destination_stride: c_dst_stride,
                        source_offset: c_src_off,
                        nbytes: c_nbytes,
                        inner_count: c_inner_count,
                        inner_source_stride: c_inner_src_stride,
                        inner_destination_stride: c_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let addrs: HashMap<&str, u64> = [("a", addr_a), ("b", addr_b), ("c", addr_c)]
            .into_iter()
            .collect();
        let chunks = collect_tier_chunks_for_addresses(
            |name| addrs[name],
            &files,
            &core,
            chunk_bytes,
            Memory::MappedHost,
        )
        .unwrap();
        // Every strip-mined chunk must stay within chunk_bytes (1 MiB).
        assert!(chunks.iter().all(|c| c.nbytes <= chunk_bytes));
        // Field A must emit 2 records * 5 batched inner chunks = 10 Strided chunks.
        let strided_chunks = chunks
            .iter()
            .filter(|c| matches!(c.target, ChunkTarget::Strided { .. }))
            .count();
        assert_eq!(strided_chunks, 10);
        // Fields B (2*3*1 = 6) and C (2*2*2 = 8) must emit 14 Contiguous chunks.
        let contiguous_chunks = chunks
            .iter()
            .filter(|c| matches!(c.target, ChunkTarget::Contiguous { .. }))
            .count();
        assert_eq!(contiguous_chunks, 14);

        let peer_flagged: Vec<AtomicBool> = (0..core.allocations.len())
            .map(|_| AtomicBool::new(false))
            .collect();
        let max_buf = chunks.iter().map(|c| c.read_range().2).max().unwrap();
        let mut scratch = vec![0u8; max_buf];
        for chunk in &chunks {
            let bytes = chunk.read(&chunk.file, &mut scratch).unwrap();
            unsafe {
                apply_chunk_cpu(chunk, bytes, &[], &peer_flagged, &[], &[]);
            }
        }

        // Verify A, B, and C outputs and untouched zero gaps.
        let dst_a = dst_a.as_slice();
        let dst_b = dst_b.as_slice();
        let dst_c = dst_c.as_slice();
        assert!(dst_a[..4096].iter().all(|&b| b == 0));
        assert!(dst_b[..4096].iter().all(|&b| b == 0));
        assert!(dst_c[..4096].iter().all(|&b| b == 0));
        for r in 0..record_count {
            let rec = r * record_stride;
            for i in 0..a_inner_count {
                let dst = 4096 + r * a_dst_stride + i * a_inner_dst_stride;
                let src = rec + a_src_off + i * a_inner_src_stride;
                assert_eq!(&dst_a[dst..dst + a_nbytes], &blob[src..src + a_nbytes]);
                assert!(dst_a[dst + a_nbytes..dst + a_inner_dst_stride].iter().all(|&b| b == 0));
            }
            for i in 0..b_inner_count {
                let dst = 4096 + r * b_dst_stride + i * b_inner_dst_stride;
                let src = rec + b_src_off + i * b_inner_src_stride;
                assert_eq!(&dst_b[dst..dst + b_nbytes], &blob[src..src + b_nbytes]);
                assert!(dst_b[dst + b_nbytes..dst + b_inner_dst_stride].iter().all(|&b| b == 0));
            }
            for i in 0..c_inner_count {
                let dst = 4096 + r * c_dst_stride + i * c_inner_dst_stride;
                let src = rec + c_src_off + i * c_inner_src_stride;
                assert_eq!(&dst_c[dst..dst + c_nbytes], &blob[src..src + c_nbytes]);
                assert!(dst_c[dst + c_nbytes..dst + c_inner_dst_stride].iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn strided_3d_interleaved_column_shards_cuda_unaligned_file_offset() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path_s0 = std::env::temp_dir().join(format!("helios-cuda-3d-s0-{pid}.bin"));
        let path_s1 = std::env::temp_dir().join(format!("helios-cuda-3d-s1-{pid}.bin"));
        let _guard = TempFileGuard(vec![path_s0.clone(), path_s1.clone()]);

        // Unaligned file offsets so `skip = file_offset % 4096` is nonzero for both shards.
        let s0_file_off = 137usize;
        let s1_file_off = 4096 + 513;
        let record_count = 6usize;
        let inner_count = 16usize;
        let col_nbytes = 64usize;
        let shard_inner_src_stride = 80usize; // includes 16B intra-row padding in source
        let shard_record_stride = inner_count * shard_inner_src_stride + 32; // extra tail pad
        let dst_row_stride = 128usize; // two 64B interleaved column shards per row
        let dst_record_stride = inner_count * dst_row_stride;
        let dst_gap = 256usize;
        let dst_total = dst_gap + record_count * dst_record_stride;

        let mut blob_s0 = vec![0xE1u8; s0_file_off + record_count * shard_record_stride];
        let mut blob_s1 = vec![0xE2u8; s1_file_off + record_count * shard_record_stride];
        for r in 0..record_count {
            for row in 0..inner_count {
                for b in 0..col_nbytes {
                    blob_s0[s0_file_off + r * shard_record_stride + row * shard_inner_src_stride + b] =
                        ((r * 41 + row * 13 + b + 5) & 0xff) as u8;
                    blob_s1[s1_file_off + r * shard_record_stride + row * shard_inner_src_stride + b] =
                        ((r * 59 + row * 17 + b + 131) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path_s0, &blob_s0).unwrap();
        std::fs::write(&path_s1, &blob_s1).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "s0.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path_s0).unwrap()), 0, blob_s0.len() as u64),
        );
        payloads.insert(
            "s1.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path_s1).unwrap()), 0, blob_s1.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let mut resources = HashMap::new();
        resources.insert(
            "strided/s0".into(),
            wire::Span {
                filename: "s0.bin".into(),
                offset: s0_file_off as u64,
                nbytes: (record_count * shard_record_stride) as u64,
            },
        );
        resources.insert(
            "strided/s1".into(),
            wire::Span {
                filename: "s1.bin".into(),
                offset: s1_file_off as u64,
                nbytes: (record_count * shard_record_stride) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![Allocation {
                name: "w3d".into(),
                nbytes: dst_total,
                alignment: 256,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
            }],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/s0".into(),
                    offset: 0,
                    record_stride: shard_record_stride,
                    record_count,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "w3d".into(),
                        destination_offset: dst_gap,
                        destination_stride: dst_record_stride,
                        source_offset: 0,
                        nbytes: col_nbytes,
                        inner_count,
                        inner_source_stride: shard_inner_src_stride,
                        inner_destination_stride: dst_row_stride,
                    }],
                },
                StridedInitializer {
                    resource: "strided/s1".into(),
                    offset: 0,
                    record_stride: shard_record_stride,
                    record_count,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "w3d".into(),
                        destination_offset: dst_gap + col_nbytes,
                        destination_stride: dst_record_stride,
                        source_offset: 0,
                        nbytes: col_nbytes,
                        inner_count,
                        inner_source_stride: shard_inner_src_stride,
                        inner_destination_stride: dst_row_stride,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D interleaved shards", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, 1, &[], &[]).unwrap();
            let mut got = vec![0x5Au8; dst_total];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got.as_mut_ptr().cast(),
                        owner.allocations["w3d"].address,
                        dst_total,
                    ),
                )
                .unwrap();
            assert!(got[..dst_gap].iter().all(|&b| b == 0));
            for r in 0..record_count {
                for row in 0..inner_count {
                    let row_dst = dst_gap + r * dst_record_stride + row * dst_row_stride;
                    let s0_src = s0_file_off + r * shard_record_stride + row * shard_inner_src_stride;
                    let s1_src = s1_file_off + r * shard_record_stride + row * shard_inner_src_stride;
                    assert_eq!(&got[row_dst..row_dst + col_nbytes], &blob_s0[s0_src..s0_src + col_nbytes]);
                    assert_eq!(
                        &got[row_dst + col_nbytes..row_dst + dst_row_stride],
                        &blob_s1[s1_src..s1_src + col_nbytes]
                    );
                }
            }
        }
    }

    #[test]
    fn strided_3d_oversized_record_cuda_exercises_batched_inner_and_wide_stride_fallbacks() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("helios-cuda-3d-oversized-{pid}.bin"));
        let _guard = TempFileGuard(vec![path.clone()]);

        // ranks = 4 -> chunk_bytes = 1 MiB.
        let ranks = 4usize;
        let record_stride = MAX_STRIDED_WHOLE_RECORD + 4096;
        let record_count = 2usize;
        let lead_unaligned = 257usize;
        let total_len = lead_unaligned + record_stride * record_count;

        // Field 0: batched inner strip-mining (`first_inner > 0`), 10 inner rows at 384 KiB stride (<= 1 MiB).
        let f0_src_off = 0usize;
        let f0_inner_count = 10usize;
        let f0_inner_src_stride = 384 * 1024usize;
        let f0_nbytes = 4096usize;
        let f0_inner_dst_stride = 8192usize;
        let f0_dst_stride = f0_inner_count * f0_inner_dst_stride;

        // Field 1: wide inner stride fallback (`inner_source_stride > chunk_bytes`), 3 inner rows at 1.5 MiB stride.
        let f1_src_off = 5 << 20;
        let f1_inner_count = 3usize;
        let f1_inner_src_stride = (3 << 19) + 4096;
        let f1_nbytes = 8192usize;
        let f1_inner_dst_stride = 16384usize;
        let f1_dst_stride = f1_inner_count * f1_inner_dst_stride;

        let mut blob = vec![0xB4u8; total_len];
        for r in 0..record_count {
            let rec = lead_unaligned + r * record_stride;
            for i in 0..f0_inner_count {
                let start = rec + f0_src_off + i * f0_inner_src_stride;
                for k in 0..f0_nbytes {
                    blob[start + k] = ((r * 67 + i * 23 + (k % 239) + 11) & 0xff) as u8;
                }
            }
            for i in 0..f1_inner_count {
                let start = rec + f1_src_off + i * f1_inner_src_stride;
                for k in 0..f1_nbytes {
                    blob[start + k] = ((r * 83 + i * 37 + (k % 229) + 19) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path, &blob).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "big.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path).unwrap()), 0, blob.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let w0_bytes = 256 + record_count * f0_dst_stride;
        let w1_bytes = 256 + record_count * f1_dst_stride;
        let mut resources = HashMap::new();
        resources.insert(
            "strided/big".into(),
            wire::Span {
                filename: "big.bin".into(),
                offset: lead_unaligned as u64,
                nbytes: (record_stride * record_count) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "w_batched".into(),
                    nbytes: w0_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w_wide".into(),
                    nbytes: w1_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/big".into(),
                offset: 0,
                record_stride,
                record_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "w_batched".into(),
                        destination_offset: 256,
                        destination_stride: f0_dst_stride,
                        source_offset: f0_src_off,
                        nbytes: f0_nbytes,
                        inner_count: f0_inner_count,
                        inner_source_stride: f0_inner_src_stride,
                        inner_destination_stride: f0_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "w_wide".into(),
                        destination_offset: 256,
                        destination_stride: f1_dst_stride,
                        source_offset: f1_src_off,
                        nbytes: f1_nbytes,
                        inner_count: f1_inner_count,
                        inner_source_stride: f1_inner_src_stride,
                        inner_destination_stride: f1_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D oversized strip-mining", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, ranks, &[], &[]).unwrap();

            let mut got_w0 = vec![0x5Au8; w0_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w0.as_mut_ptr().cast(),
                        owner.allocations["w_batched"].address,
                        w0_bytes,
                    ),
                )
                .unwrap();
            assert!(got_w0[..256].iter().all(|&b| b == 0));
            for r in 0..record_count {
                let rec = lead_unaligned + r * record_stride;
                for i in 0..f0_inner_count {
                    let dst = 256 + r * f0_dst_stride + i * f0_inner_dst_stride;
                    let src = rec + f0_src_off + i * f0_inner_src_stride;
                    assert_eq!(&got_w0[dst..dst + f0_nbytes], &blob[src..src + f0_nbytes]);
                    assert!(
                        got_w0[dst + f0_nbytes..dst + f0_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }

            let mut got_w1 = vec![0x5Au8; w1_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_w1.as_mut_ptr().cast(),
                        owner.allocations["w_wide"].address,
                        w1_bytes,
                    ),
                )
                .unwrap();
            assert!(got_w1[..256].iter().all(|&b| b == 0));
            for r in 0..record_count {
                let rec = lead_unaligned + r * record_stride;
                for i in 0..f1_inner_count {
                    let dst = 256 + r * f1_dst_stride + i * f1_inner_dst_stride;
                    let src = rec + f1_src_off + i * f1_inner_src_stride;
                    assert_eq!(&got_w1[dst..dst + f1_nbytes], &blob[src..src + f1_nbytes]);
                    assert!(
                        got_w1[dst + f1_nbytes..dst + f1_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }
        }
    }

    #[test]
    fn strided_3d_mixed_device_and_mapped_host_cuda_recycles_staging_slots_across_ranks() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let (major, minor) = cuda_driver_arch();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("helios-cuda-3d-mixed-{pid}.bin"));
        let _guard = TempFileGuard(vec![path.clone()]);

        // ranks = 4 -> chunk_bytes = 1 MiB.
        // record_stride = 600 KiB -> records_per_chunk = 1 -> 8 records produce 8 chunks (> SLOTS = 4),
        // exercising full staging-slot recycling across both Device and MappedHost fields in one 3D initializer.
        let ranks = 4usize;
        let record_count = 8usize;
        let inner_count = 4usize;
        let dev_nbytes = 64 * 1024usize;
        let dev_inner_src_stride = 100 * 1024usize;
        let dev_inner_dst_stride = 80 * 1024usize;
        let dev_dst_stride = inner_count * dev_inner_dst_stride;

        let host_src_off = 400 * 1024usize;
        let host_nbytes = 32 * 1024usize;
        let host_inner_src_stride = 48 * 1024usize;
        let host_inner_dst_stride = 40 * 1024usize;
        let host_dst_stride = inner_count * host_inner_dst_stride;
        let record_stride = 600 * 1024usize;
        let lead = 77usize;

        let mut blob = vec![0xA3u8; lead + record_count * record_stride];
        for r in 0..record_count {
            let rec = lead + r * record_stride;
            for i in 0..inner_count {
                let d_start = rec + i * dev_inner_src_stride;
                for k in 0..dev_nbytes {
                    blob[d_start + k] = ((r * 31 + i * 7 + (k / 512) + (k % 211) + 1) & 0xff) as u8;
                }
                let h_start = rec + host_src_off + i * host_inner_src_stride;
                for k in 0..host_nbytes {
                    blob[h_start + k] = ((r * 47 + i * 11 + (k / 512) + (k % 197) + 9) & 0xff) as u8;
                }
            }
        }
        std::fs::write(&path, &blob).unwrap();

        let mut payloads = HashMap::new();
        payloads.insert(
            "mixed.bin".into(),
            PayloadFile::new(Arc::new(File::open(&path).unwrap()), 0, blob.len() as u64),
        );
        let files = TestMultiFiles {
            root: std::env::temp_dir(),
            payloads,
        };

        let dev_bytes = 256 + record_count * dev_dst_stride;
        let host_bytes = (4096 + record_count * host_dst_stride).next_multiple_of(4096);
        let mut resources = HashMap::new();
        resources.insert(
            "strided/mixed".into(),
            wire::Span {
                filename: "mixed.bin".into(),
                offset: lead as u64,
                nbytes: (record_count * record_stride) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [major, minor],
            allocations: vec![
                Allocation {
                    name: "dev3d".into(),
                    nbytes: dev_bytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "host3d".into(),
                    nbytes: host_bytes,
                    alignment: 4096,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1001_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/mixed".into(),
                offset: 0,
                record_stride,
                record_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "dev3d".into(),
                        destination_offset: 256,
                        destination_stride: dev_dst_stride,
                        source_offset: 0,
                        nbytes: dev_nbytes,
                        inner_count,
                        inner_source_stride: dev_inner_src_stride,
                        inner_destination_stride: dev_inner_dst_stride,
                    },
                    StridedField {
                        allocation: "host3d".into(),
                        destination_offset: 4096,
                        destination_stride: host_dst_stride,
                        source_offset: host_src_off,
                        nbytes: host_nbytes,
                        inner_count,
                        inner_source_stride: host_inner_src_stride,
                        inner_destination_stride: host_inner_dst_stride,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let plan = tier_io_plan(&files, &core, ranks, Memory::Device).unwrap();
        let planned = collect_tier_chunks_for_addresses(
            |_| 0,
            &files,
            &core,
            plan.chunk_bytes,
            Memory::Device,
        )
        .unwrap();
        assert!(
            !planned.is_empty(),
            "expected non-empty device chunks"
        );

        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("CUDA 3D mixed Device+MappedHost", None);
        unsafe {
            owner.allocate(&core, &phase).unwrap();
            load(&owner, &files, &core, &phase, ranks, &[], &[]).unwrap();

            let mut got_dev = vec![0x5Au8; dev_bytes];
            owner
                .driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (owner.driver.download)(
                        got_dev.as_mut_ptr().cast(),
                        owner.allocations["dev3d"].address,
                        dev_bytes,
                    ),
                )
                .unwrap();
            assert!(got_dev[..256].iter().all(|&b| b == 0));

            let got_host = std::slice::from_raw_parts(
                owner.allocations["host3d"].address as *const u8,
                host_bytes,
            );
            assert!(got_host[..4096].iter().all(|&b| b == 0));

            for r in 0..record_count {
                let rec = lead + r * record_stride;
                for i in 0..inner_count {
                    let d_dst = 256 + r * dev_dst_stride + i * dev_inner_dst_stride;
                    let d_src = rec + i * dev_inner_src_stride;
                    assert_eq!(&got_dev[d_dst..d_dst + dev_nbytes], &blob[d_src..d_src + dev_nbytes]);
                    assert!(
                        got_dev[d_dst + dev_nbytes..d_dst + dev_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );

                    let h_dst = 4096 + r * host_dst_stride + i * host_inner_dst_stride;
                    let h_src = rec + host_src_off + i * host_inner_src_stride;
                    assert_eq!(&got_host[h_dst..h_dst + host_nbytes], &blob[h_src..h_src + host_nbytes]);
                    assert!(
                        got_host[h_dst + host_nbytes..h_dst + host_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0)
                    );
                }
            }
        }
    }

    #[test]
    fn mapped_host_loader_uses_zero_copy_when_aligned_and_preserves_unaligned_edges() {
        let path = std::env::temp_dir().join(format!(
            "helios-mapped-host-load-{}",
            std::process::id()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let total = 4 * BLOCK + 513;
        let data: Vec<u8> = (0..total).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();

        let cases = [
            // Perfectly aligned: 100% zero-copy direct read.
            (0u64, 0usize, 3 * BLOCK, true),
            // Matching non-zero mod 4096: staged head + zero-copy body + staged tail.
            (137u64, 137usize, 3 * BLOCK + 111, true),
            // Mismatched mod 4096: clean staged fallback.
            (137u64, 19usize, 2 * BLOCK + 73, false),
        ];

        let phase = StartupProgress::silent().phase("Load weights", None);
        for (file_off, dst_off, len, expect_direct_body) in cases {
            let mut dest = AlignedBuffer::new(dst_off + len + BLOCK).unwrap();
            dest.fill(0x5a);
            let dst_addr = dest.address as u64 + dst_off as u64;
            let mut chunks = Vec::new();
            push_span_chunks(
                &mut chunks,
                &pinned,
                file_off,
                dst_addr,
                len,
                2 * BLOCK,
                2 * BLOCK,
                Memory::MappedHost,
                None,
                0,
            );
            assert_eq!(
                chunks.iter().any(Chunk::can_read_direct_into_host),
                expect_direct_body
            );
            let cancel = AtomicBool::new(false);
            let flagged = unsafe {
                load_mapped_host_chunks(
                    &chunks,
                    Path::new("fixture"),
                    &phase,
                    4,
                    4,
                    &cancel,
                    None,
                    &[],
                    &[],
                )
            }
            .unwrap();
            assert!(flagged.is_empty());
            let got = unsafe { &dest.as_slice()[dst_off..dst_off + len] };
            let expected = &data[file_off as usize..file_off as usize + len];
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn cancelled_startup_leaves_pending_weight_chunks_untouched() {
        let path = std::env::temp_dir().join(format!("helios-cancel-weights-{}", std::process::id()));
        let _guard = TempFileGuard(vec![path.clone()]);
        std::fs::write(&path, vec![0x41; 2 * BLOCK]).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let mut dest = AlignedBuffer::new(2 * BLOCK).unwrap();
        dest.fill(0x55);
        let base = dest.address as u64;
        let end = base + BLOCK as u64;
        let chunks = [
            test_mapped_host_chunk(file.clone(), 0, base, BLOCK),
            test_mapped_host_chunk(file, BLOCK as u64, end, BLOCK),
        ];
        let gate = RegistrationGate::new(vec![end, end + BLOCK as u64]);
        gate.advance();
        let requested = Arc::new(AtomicBool::new(false));
        let (progress, _) = StartupProgress::observed_with_cancel(requested.clone());
        let (background, _) = progress.background();
        let phase = background.phase("Load weights", Some((2 * BLOCK) as u64));
        let stop_workers = AtomicBool::new(false);
        thread::scope(|scope| {
            // SAFETY: The destination stays allocated and unread until the loader joins.
            let worker = scope.spawn(|| unsafe {
                load_mapped_host_chunks(
                    &chunks, &path, &phase, 2, 1, &stop_workers, Some(&gate), &[], &[],
                )
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while phase.completed() == 0
                && !worker.is_finished()
                && std::time::Instant::now() < deadline
            {
                thread::yield_now();
            }
            requested.store(true, Ordering::Release);
            gate.advance();
            assert!(matches!(
                worker.join().unwrap(),
                Err(crate::Error::Execution(crate::ExecutionError::LoadCancelled))
            ));
        });
        assert_eq!(phase.completed(), BLOCK as u64);
        let bytes = unsafe { dest.as_slice() };
        assert_eq!(&bytes[..BLOCK], &[0x41; BLOCK]);
        assert_eq!(&bytes[BLOCK..], &[0x55; BLOCK]);
    }

    #[test]
    fn mapped_host_loader_errors_on_premature_gate_close_and_wakes_siblings_on_io_error() {
        let path = std::env::temp_dir().join(format!(
            "helios-mapped-host-errors-{}",
            std::process::id()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        let data = vec![0x42u8; BLOCK];
        file.write_all(&data).unwrap();
        file.sync_all().unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();

        let phase = StartupProgress::silent().phase("Load weights", None);
        let dest = AlignedBuffer::new(2 * BLOCK).unwrap();
        let dst0 = dest.address as u64;
        let dst1 = dst0 + BLOCK as u64;

        // 1. Premature non-cancelled gate closure must return an error, not silent Ok.
        let gate = RegistrationGate::new(vec![dst0 + BLOCK as u64, dst1 + BLOCK as u64]);
        gate.close();
        let mut chunks = Vec::new();
        push_span_chunks(
            &mut chunks,
            &pinned,
            0,
            dst0,
            BLOCK,
            BLOCK,
            BLOCK,
            Memory::MappedHost,
            None,
            0,
        );
        let cancel = AtomicBool::new(false);
        let err = unsafe {
            load_mapped_host_chunks(
                &chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                Some(&gate),
                &[],
                &[],
            )
        }
        .unwrap_err();
        assert!(
            err.to_string().contains("registration closed"),
            "unexpected error: {err}"
        );

        // 2. Externally cancelled gate closure returns Ok so the caller's root error surfaces.
        let gate = RegistrationGate::new(vec![dst0 + BLOCK as u64]);
        let cancel = AtomicBool::new(true);
        gate.close();
        let res = unsafe {
            load_mapped_host_chunks(
                &chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                Some(&gate),
                &[],
                &[],
            )
        };
        assert!(res.is_ok());

        // 3. An I/O error on chunk 0 must close the gate so a sibling parked on chunk 1 wakes.
        let gate = RegistrationGate::new(vec![dst0 + BLOCK as u64, dst1 + BLOCK as u64]);
        gate.advance(); // chunk 0 ready, chunk 1 still waiting
        let mut two_chunks = Vec::new();
        // Chunk 0 reads past EOF -> guaranteed I/O error.
        push_span_chunks(
            &mut two_chunks,
            &pinned,
            (4 * BLOCK) as u64,
            dst0,
            BLOCK,
            BLOCK,
            BLOCK,
            Memory::MappedHost,
            None,
            0,
        );
        // Chunk 1 requires gate index 1 (never advanced), so worker 1 parks in wait_for.
        push_span_chunks(
            &mut two_chunks,
            &pinned,
            0,
            dst1,
            BLOCK,
            BLOCK,
            BLOCK,
            Memory::MappedHost,
            None,
            BLOCK,
        );
        let cancel = AtomicBool::new(false);
        let err = unsafe {
            load_mapped_host_chunks(
                &two_chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                Some(&gate),
                &[],
                &[],
            )
        }
        .unwrap_err();
        assert!(
            err.to_string().contains("short model payload read")
                || err.to_string().contains("read fixture"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn registration_gate_orders_chunk_indices_and_wakes_on_advance_and_close() {
        let gate = RegistrationGate::new(vec![0x2000_0000, 0x4000_0000, 0x6000_0000]);
        assert_eq!(gate.required_index(0x1000_0000, 4096), 0);
        // Spans boundary between chunk 0 and chunk 1 -> requires chunk 1.
        assert_eq!(gate.required_index(0x1FFF_F000, 8192), 1);
        assert_eq!(gate.required_index(0x4000_0000, 4096), 2);

        let cancel = AtomicBool::new(false);
        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                assert!(gate.wait_for(0, &cancel));
                assert!(gate.wait_for(1, &cancel));
                // Chunk 2 will be closed before advancing -> returns false.
                assert!(!gate.wait_for(2, &cancel));
            });
            gate.advance();
            gate.advance();
            gate.close();
            waiter.join().unwrap();
        });
    }

    struct TestSingleFile {
        path: std::path::PathBuf,
        payload: PayloadFile,
    }

    impl Files for TestSingleFile {
        fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
            core.resources
                .get(key)
                .ok_or_else(|| invalid(format!("missing resource {key}")))
        }
        fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
            Ok((&self.payload, self.payload.start + span.offset))
        }
        fn read(&self, _core: &Core, _key: &str) -> Result<Vec<u8>> {
            unreachable!()
        }
        fn records<'a>(&'a self, _core: &Core, _key: &str) -> Result<RecordReader<'a>> {
            unreachable!()
        }
        fn path(&self) -> &std::path::Path {
            &self.path
        }
        fn source_index(&self, _span: &wire::Span) -> Result<usize> {
            Ok(0)
        }
        fn asset_path(&self, _span: &wire::Span) -> Result<std::path::PathBuf> {
            Ok(self.path.clone())
        }
        fn release_page_cache(&self) {}
        fn retained_files(&self) -> Result<Vec<Arc<File>>> {
            Ok(vec![])
        }
        fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
            Box::new(std::iter::empty())
        }
        fn validate(&self, _core: &Core) -> Result<()> {
            Ok(())
        }
        fn resource_reader<'a>(
            &'a self,
            _core: &Core,
            _key: &str,
        ) -> Result<Box<dyn std::io::Read + 'a>> {
            unreachable!()
        }
    }

    #[test]
    fn mixed_tier_strided_initializer_avoids_duplicate_reads_and_double_counting() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        // Mixed-tier strided records: 5 records x 44 KiB = 32 KiB dev0 + 8 KiB dev1 + 2 KiB host +
        // 2 KiB padding. Plus a single-tier device strided initializer (3 records x 16 KiB).
        let mixed_stride = 44 * 1024usize;
        let mixed_count = 5usize;
        let f0_len = 32 * 1024usize;
        let f1_len = 8 * 1024usize;
        let f2_len = 2 * 1024usize;
        let single_stride = 16 * 1024usize;
        let single_count = 3usize;
        let single_field_len = 12 * 1024usize;

        let mixed_offset = 4096usize;
        let single_offset = mixed_offset + mixed_stride * mixed_count;
        let total_len = single_offset + single_stride * single_count;

        let mut blob = vec![0xEEu8; total_len];
        for r in 0..mixed_count {
            let base = mixed_offset + r * mixed_stride;
            for i in 0..f2_len {
                blob[base + f0_len + f1_len + i] = ((r * 71 + i * 7 + 3) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "helios-mixed-strided-cpu-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
        let files = TestSingleFile {
            path: path.clone(),
            payload: PayloadFile::new(pinned, 0, total_len as u64),
        };

        let mut resources = HashMap::new();
        resources.insert(
            "strided/mixed".into(),
            wire::Span {
                filename: String::new(),
                offset: mixed_offset as u64,
                nbytes: (mixed_stride * mixed_count) as u64,
            },
        );
        resources.insert(
            "strided/dev_only".into(),
            wire::Span {
                filename: String::new(),
                offset: single_offset as u64,
                nbytes: (single_stride * single_count) as u64,
            },
        );

        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "w0".into(),
                    nbytes: mixed_count * f0_len,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "w1".into(),
                    nbytes: mixed_count * f1_len + single_count * single_field_len,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "h2".into(),
                    nbytes: (mixed_count * f2_len).next_multiple_of(BLOCK),
                    alignment: BLOCK,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![
                StridedInitializer {
                    resource: "strided/mixed".into(),
                    offset: 0,
                    record_stride: mixed_stride,
                    record_count: mixed_count,
                    is_weight_payload: false,
                    fields: vec![
                        StridedField {
                            allocation: "w0".into(),
                            destination_offset: 0,
                            destination_stride: f0_len,
                            source_offset: 0,
                            nbytes: f0_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "w1".into(),
                            destination_offset: 0,
                            destination_stride: f1_len,
                            source_offset: f0_len,
                            nbytes: f1_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                        StridedField {
                            allocation: "h2".into(),
                            destination_offset: 0,
                            destination_stride: f2_len,
                            source_offset: f0_len + f1_len,
                            nbytes: f2_len,
                            inner_count: 1,
                            inner_source_stride: 0,
                            inner_destination_stride: 0,
                        },
                    ],
                },
                StridedInitializer {
                    resource: "strided/dev_only".into(),
                    offset: 0,
                    record_stride: single_stride,
                    record_count: single_count,
                    is_weight_payload: false,
                    fields: vec![StridedField {
                        allocation: "w1".into(),
                        destination_offset: mixed_count * f1_len,
                        destination_stride: single_field_len,
                        source_offset: 0,
                        nbytes: single_field_len,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    }],
                },
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let expected_dev_bytes =
            (mixed_count * (f0_len + f1_len) + single_count * single_stride) as u64;
        let expected_host_bytes = (mixed_count * f2_len) as u64;
        assert_eq!(core.strided_read_bytes_for(Memory::Device), expected_dev_bytes);
        assert_eq!(
            core.strided_read_bytes_for(Memory::MappedHost),
            expected_host_bytes
        );

        let mut host_buf = AlignedBuffer::new((mixed_count * f2_len).next_multiple_of(BLOCK)).unwrap();
        host_buf.fill(0x5a);
        let addresses = |name: &str| match name {
            "w0" => 0x0800_0000_0000,
            "w1" => 0x0800_1000_0000,
            "h2" => host_buf.address as u64,
            other => panic!("unexpected allocation {other}"),
        };

        let dev_chunks =
            collect_tier_chunks_for_addresses(addresses, &files, &core, 1 << 20, Memory::Device)
                .unwrap();
        let host_chunks = collect_tier_chunks_for_addresses(
            addresses,
            &files,
            &core,
            1 << 20,
            Memory::MappedHost,
        )
        .unwrap();

        let dev_total: u64 = dev_chunks.iter().map(|c| c.nbytes as u64).sum();
        let host_total: u64 = host_chunks.iter().map(|c| c.nbytes as u64).sum();
        assert_eq!(dev_total, expected_dev_bytes);
        assert_eq!(host_total, expected_host_bytes);

        // Adjacent device fields w0 + w1 coalesce into one 40 KiB read per record (5 mixed + 1 single).
        assert_eq!(dev_chunks.len(), mixed_count + 1);
        assert_eq!(host_chunks.len(), mixed_count);

        // Device and MappedHost aligned direct-I/O block reads must be strictly disjoint.
        for d in &dev_chunks {
            let (d_start, _, d_len) = d.read_range();
            let d_end = d_start + d_len as u64;
            for h in &host_chunks {
                let (h_start, _, h_len) = h.read_range();
                let h_end = h_start + h_len as u64;
                assert!(
                    d_end <= h_start || h_end <= d_start,
                    "overlapping aligned read between device [{d_start}..{d_end}) and host [{h_start}..{h_end})"
                );
            }
        }

        // Verify the MappedHost chunks scatter the exact host field bytes into host_buf.
        let phase = StartupProgress::silent().phase("Load weights", Some(expected_host_bytes));
        let cancel = AtomicBool::new(false);
        let flagged = unsafe {
            load_mapped_host_chunks(
                &host_chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                None,
                &[],
                &[],
            )
        }
        .unwrap();
        assert!(flagged.is_empty());
        for r in 0..mixed_count {
            let src_start = mixed_offset + r * mixed_stride + f0_len + f1_len;
            let dst_start = r * f2_len;
            assert_eq!(
                unsafe { &host_buf.as_slice()[dst_start..dst_start + f2_len] },
                &blob[src_start..src_start + f2_len]
            );
        }
    }

    #[test]
    fn device_strided_initializer_wider_than_chunk_bytes_stays_within_staging_budget() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        let stride = MAX_STRIDED_WHOLE_RECORD; // 16 MiB (> 1..8 MiB plan.chunk_bytes)
        let record_count = 4usize;
        let path = std::env::temp_dir().join(format!(
            "helios-wide-strided-cpu-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, [0u8; BLOCK]).unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
        let files = TestSingleFile {
            path,
            payload: PayloadFile::new(pinned, 0, (stride * record_count) as u64),
        };

        let mut resources = HashMap::new();
        resources.insert(
            "strided/wide".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: (stride * record_count) as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "w".into(),
                nbytes: stride * record_count,
                alignment: 256,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: None,
                memory: Memory::Device,
                sizing: None,
            }],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/wide".into(),
                offset: 0,
                record_stride: stride,
                record_count,
                is_weight_payload: false,
                fields: vec![StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: stride,
                    source_offset: 0,
                    nbytes: stride,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let payload_bytes = core.strided_read_bytes_for(Memory::Device);
        for (ranks, ram) in [
            (4usize, Some(128u64 << 30)),
            (8usize, Some(512u64 << 30)),
            (4usize, Some(16u64 << 30)),
            (1usize, Some(1u64 << 30)),
        ] {
            let plan = choose_io_plan(ranks, 64, 1 << 20, ram, payload_bytes, true);
            assert!(stride > plan.chunk_bytes);
            let chunks = collect_tier_chunks_for_addresses(
                |_| 0x0800_0000_0000,
                &files,
                &core,
                plan.chunk_bytes,
                Memory::Device,
            )
            .unwrap();
            let chunk_size = chunks.iter().map(|c| c.read_range().2).max().unwrap();
            let count = device_staging_slots(plan, chunks.len(), chunk_size, 0);
            let expected_budget = ram
                .map(|r| ((r / 200) as usize).clamp(MIN_STAGING_BYTES, MAX_STAGING_BYTES))
                .unwrap_or(MAX_STAGING_BYTES);
            let total_staging = ranks * count * chunk_size;
            assert!(
                total_staging <= expected_budget && total_staging <= MAX_STAGING_BYTES,
                "ranks={ranks} ram={ram:?} plan={plan:?} chunk_size={chunk_size} count={count} total={total_staging} budget={expected_budget}"
            );
        }

        // Defense-in-depth: device_staging_slots also clamps slots against per_rank_budget
        // if chunk_size ever exceeds plan.chunk_bytes.
        let tp4 = choose_io_plan(4, 32, 1 << 20, Some(128 << 30), 64 << 30, true);
        assert_eq!(device_staging_slots(tp4, 32, 16 << 20, 0), 2);
    }

    #[test]
    fn mixed_tier_strided_coalesces_direct_io_blocks_and_scatters_exact_bytes() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        // 256 interleaved records of 8 device bytes + 8 host bytes packed into one 4 KiB block.
        let record_count = 256usize;
        let record_stride = 16usize;
        let field_len = 8usize;
        let mut blob = vec![0u8; record_count * record_stride];
        for r in 0..record_count {
            let base = r * record_stride;
            for i in 0..field_len {
                blob[base + i] = ((r * 13 + i + 1) & 0xff) as u8;
                blob[base + field_len + i] = ((r * 29 + i + 7) & 0xff) as u8;
            }
        }
        let path = std::env::temp_dir().join(format!(
            "helios-mixed-coalesce-block-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &blob).unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();
        let files = TestSingleFile {
            path: path.clone(),
            payload: PayloadFile::new(pinned, 0, blob.len() as u64),
        };

        let mut resources = HashMap::new();
        resources.insert(
            "strided/packed".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: blob.len() as u64,
            },
        );
        let core = Core {
            resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "dev".into(),
                    nbytes: record_count * field_len,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "host".into(),
                    nbytes: BLOCK,
                    alignment: BLOCK,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/packed".into(),
                offset: 0,
                record_stride,
                record_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "dev".into(),
                        destination_offset: 0,
                        destination_stride: field_len,
                        source_offset: 0,
                        nbytes: field_len,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                    StridedField {
                        allocation: "host".into(),
                        destination_offset: 0,
                        destination_stride: field_len,
                        source_offset: field_len,
                        nbytes: field_len,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        core.validate().unwrap();

        let mut host_buf = AlignedBuffer::new(BLOCK).unwrap();
        host_buf.fill(0x5a);
        let addresses = |name: &str| match name {
            "dev" => 0x0800_0000_0000,
            "host" => host_buf.address as u64,
            other => panic!("unexpected allocation {other}"),
        };

        let dev_chunks =
            collect_tier_chunks_for_addresses(addresses, &files, &core, 1 << 20, Memory::Device)
                .unwrap();
        let host_chunks = collect_tier_chunks_for_addresses(
            addresses,
            &files,
            &core,
            1 << 20,
            Memory::MappedHost,
        )
        .unwrap();

        // Each tier reads the shared 4 KiB block once rather than 256 times.
        assert_eq!(dev_chunks.len(), 1);
        assert_eq!(dev_chunks[0].read_range(), (0, 0, BLOCK));
        assert_eq!(host_chunks.len(), 1);
        assert_eq!(host_chunks[0].read_range(), (0, field_len, BLOCK));

        let (progress, observation) = StartupProgress::observed();
        let host_total = planned_bytes(&host_chunks);
        let phase = progress.phase("Load weights", Some(host_total));
        let cancel = AtomicBool::new(false);
        let flagged = unsafe {
            load_mapped_host_chunks(
                &host_chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                None,
                &[],
                &[],
            )
        }
        .unwrap();
        assert!(flagged.is_empty());
        let snapshot = observation.snapshot().unwrap();
        assert_eq!(snapshot.completed, host_total);
        assert_eq!(snapshot.total, Some(host_total));
        for r in 0..record_count {
            let src = r * record_stride + field_len;
            let dst = r * field_len;
            assert_eq!(
                unsafe { &host_buf.as_slice()[dst..dst + field_len] },
                &blob[src..src + field_len]
            );
        }

        // Cross-record boundary coalescing with a >= BLOCK intra-record other-tier hole:
        // record r has dev0 [0..8), host [8..8192), dev1 [8192..8200) at record_stride 8200.
        // Device must skip host's middle block [4096..8192) while coalescing record 0 dev1 +
        // record 1 dev0 into a single aligned read of [8192..12288).
        let hole_stride = 8200usize;
        let hole_count = 3usize;
        let hole_blob = vec![0x3cu8; hole_stride * hole_count];
        let hole_path = std::env::temp_dir().join(format!(
            "helios-mixed-coalesce-hole-{}.bin",
            std::process::id()
        ));
        std::fs::write(&hole_path, &hole_blob).unwrap();
        let hole_pinned = Arc::new(File::open(&hole_path).unwrap());
        std::fs::remove_file(&hole_path).unwrap();
        let hole_files = TestSingleFile {
            path: hole_path,
            payload: PayloadFile::new(hole_pinned, 0, hole_blob.len() as u64),
        };
        let mut hole_resources = HashMap::new();
        hole_resources.insert(
            "strided/hole".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: hole_blob.len() as u64,
            },
        );
        let hole_core = Core {
            resources: hole_resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "d0".into(),
                    nbytes: hole_count * 8,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "d1".into(),
                    nbytes: hole_count * 8,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "h0".into(),
                    nbytes: (hole_count * (8192 - 8)).next_multiple_of(BLOCK),
                    alignment: BLOCK,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/hole".into(),
                offset: 0,
                record_stride: hole_stride,
                record_count: hole_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "d0".into(),
                        destination_offset: 0,
                        destination_stride: 8,
                        source_offset: 0,
                        nbytes: 8,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                    StridedField {
                        allocation: "h0".into(),
                        destination_offset: 0,
                        destination_stride: 8192 - 8,
                        source_offset: 8,
                        nbytes: 8192 - 8,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                    StridedField {
                        allocation: "d1".into(),
                        destination_offset: 0,
                        destination_stride: 8,
                        source_offset: 8192,
                        nbytes: 8,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        hole_core.validate().unwrap();
        let hole_dev_chunks = collect_tier_chunks_for_addresses(
            |_| 0x0800_0000_0000,
            &hole_files,
            &hole_core,
            1 << 20,
            Memory::Device,
        )
        .unwrap();
        let ranges: Vec<(u64, usize)> = hole_dev_chunks
            .iter()
            .map(|c| {
                let (off, _, len) = c.read_range();
                (off, len)
            })
            .collect();
        // Record 0 d0 [0..4096), Record 0 d1 + Record 1 d0 [8192..12288),
        // Record 1 d1 + Record 2 d0 [16384..20480), Record 2 d1 [24576..28672).
        assert_eq!(
            ranges,
            vec![(0, BLOCK), (8192, BLOCK), (16384, BLOCK), (24576, BLOCK)]
        );
    }

    #[test]
    fn planned_bytes_matches_loader_progress_on_padded_3d_mixed_and_wide_single_tier() {
        use super::super::format::{Allocation, Context, Graph, StridedField, StridedInitializer};
        use std::collections::HashMap;

        // 1. Padded 3D mixed-tier fixture matching the 3D CUDA fixture geometry:
        //    4 x 64 KiB device @ 100 KiB stride + 4 x 32 KiB host @ 48 KiB stride in 600 KiB records.
        let record_count = 4usize;
        let inner_count = 4usize;
        let dev_nbytes = 64 * 1024usize;
        let dev_inner_src_stride = 100 * 1024usize;
        let host_src_off = 400 * 1024usize;
        let host_nbytes = 32 * 1024usize;
        let host_inner_src_stride = 48 * 1024usize;
        let record_stride = 600 * 1024usize;

        let mut mixed_blob = vec![0x91u8; record_count * record_stride];
        for r in 0..record_count {
            for i in 0..inner_count {
                let start = r * record_stride + host_src_off + i * host_inner_src_stride;
                for k in 0..host_nbytes {
                    mixed_blob[start + k] = ((r * 37 + i * 11 + (k % 199)) & 0xff) as u8;
                }
            }
        }
        let mixed_path = std::env::temp_dir().join(format!(
            "helios-progress-3d-mixed-{}.bin",
            std::process::id()
        ));
        std::fs::write(&mixed_path, &mixed_blob).unwrap();
        let mixed_pinned = Arc::new(File::open(&mixed_path).unwrap());
        std::fs::remove_file(&mixed_path).unwrap();
        let mixed_files = TestSingleFile {
            path: mixed_path,
            payload: PayloadFile::new(mixed_pinned, 0, mixed_blob.len() as u64),
        };
        let mut mixed_resources = HashMap::new();
        mixed_resources.insert(
            "strided/mixed3d".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: mixed_blob.len() as u64,
            },
        );
        let mixed_core = Core {
            resources: mixed_resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![
                Allocation {
                    name: "dev3d".into(),
                    nbytes: record_count * inner_count * dev_nbytes,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                },
                Allocation {
                    name: "host3d".into(),
                    nbytes: record_count * inner_count * host_nbytes,
                    alignment: BLOCK,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(0x1000_0000_0000),
                    memory: Memory::MappedHost,
                    sizing: None,
                },
            ],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/mixed3d".into(),
                offset: 0,
                record_stride,
                record_count,
                is_weight_payload: false,
                fields: vec![
                    StridedField {
                        allocation: "dev3d".into(),
                        destination_offset: 0,
                        destination_stride: inner_count * dev_nbytes,
                        source_offset: 0,
                        nbytes: dev_nbytes,
                        inner_count,
                        inner_source_stride: dev_inner_src_stride,
                        inner_destination_stride: dev_nbytes,
                    },
                    StridedField {
                        allocation: "host3d".into(),
                        destination_offset: 0,
                        destination_stride: inner_count * host_nbytes,
                        source_offset: host_src_off,
                        nbytes: host_nbytes,
                        inner_count,
                        inner_source_stride: host_inner_src_stride,
                        inner_destination_stride: host_nbytes,
                    },
                ],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        mixed_core.validate().unwrap();

        let host_buf = AlignedBuffer::new(record_count * inner_count * host_nbytes).unwrap();
        let addresses = |name: &str| match name {
            "dev3d" => 0x0800_0000_0000,
            "host3d" => host_buf.address as u64,
            other => panic!("unexpected allocation {other}"),
        };
        let dev_chunks = collect_tier_chunks_for_addresses(
            addresses,
            &mixed_files,
            &mixed_core,
            1 << 20,
            Memory::Device,
        )
        .unwrap();
        let host_chunks = collect_tier_chunks_for_addresses(
            addresses,
            &mixed_files,
            &mixed_core,
            1 << 20,
            Memory::MappedHost,
        )
        .unwrap();

        // Preliminary estimate counts logical field bytes (384 KiB/rec), whereas planned batched
        // spans include intra-batch padding (364 KiB dev + 176 KiB host = 540 KiB/rec).
        let est_total = mixed_core.strided_read_bytes_for(Memory::Device)
            + mixed_core.strided_read_bytes_for(Memory::MappedHost);
        let planned_dev = planned_bytes(&dev_chunks);
        let planned_host = planned_bytes(&host_chunks);
        assert_eq!(est_total, (record_count * 384 * 1024) as u64);
        assert_eq!(planned_dev, (record_count * 364 * 1024) as u64);
        assert_eq!(planned_host, (record_count * 176 * 1024) as u64);
        assert!(planned_dev + planned_host > est_total);

        let (progress, observation) = StartupProgress::observed();
        let phase = progress.phase("Load weights", Some(planned_host));
        let cancel = AtomicBool::new(false);
        unsafe {
            load_mapped_host_chunks(
                &host_chunks,
                Path::new("fixture"),
                &phase,
                2,
                2,
                &cancel,
                None,
                &[],
                &[],
            )
        }
        .unwrap();
        let snap = observation.snapshot().unwrap();
        assert_eq!(snap.completed, planned_host);
        assert_eq!(snap.total, Some(planned_host));

        // 2. Wide single-tier record with omitted padding (record_stride > chunk_bytes):
        //    preliminary estimate counts full record_stride (32 KiB/rec), whereas strip-mined
        //    planned chunks read only the 20 KiB field (omitting 12 KiB trailing padding).
        let wide_stride = 32 * 1024usize;
        let wide_field = 20 * 1024usize;
        let wide_count = 3usize;
        let wide_blob: Vec<u8> = (0..wide_stride * wide_count)
            .map(|i| ((i * 19 + 5) % 251) as u8)
            .collect();
        let wide_path = std::env::temp_dir().join(format!(
            "helios-progress-wide-single-{}.bin",
            std::process::id()
        ));
        std::fs::write(&wide_path, &wide_blob).unwrap();
        let wide_pinned = Arc::new(File::open(&wide_path).unwrap());
        std::fs::remove_file(&wide_path).unwrap();
        let wide_files = TestSingleFile {
            path: wide_path,
            payload: PayloadFile::new(wide_pinned, 0, wide_blob.len() as u64),
        };
        let mut wide_resources = HashMap::new();
        wide_resources.insert(
            "strided/wide_padded".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: wide_blob.len() as u64,
            },
        );
        let wide_core = Core {
            resources: wide_resources,
            events: vec![],
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "hwide".into(),
                nbytes: wide_count * wide_field,
                alignment: BLOCK,
                file: None,
                data_spans: vec![],
                sources: vec![],
                relocations: vec![],
                address: Some(0x1000_0000_0000),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            strided_initializers: vec![StridedInitializer {
                resource: "strided/wide_padded".into(),
                offset: 0,
                record_stride: wide_stride,
                record_count: wide_count,
                is_weight_payload: false,
                fields: vec![StridedField {
                    allocation: "hwide".into(),
                    destination_offset: 0,
                    destination_stride: wide_field,
                    source_offset: 0,
                    nbytes: wide_field,
                    inner_count: 1,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![Graph {
                name: "dummy".into(),
                flags: 0,
                resource: "dummy".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            reservations: vec![],
            execution: None,
            context: Context::default(),
            external_extents: vec![],
        };
        wide_core.validate().unwrap();

        let mut wide_buf = AlignedBuffer::new(wide_count * wide_field).unwrap();
        wide_buf.fill(0x5a);
        let wide_chunks = collect_tier_chunks_for_addresses(
            |_| wide_buf.address as u64,
            &wide_files,
            &wide_core,
            16 * 1024,
            Memory::MappedHost,
        )
        .unwrap();
        let wide_est = wide_core.strided_read_bytes_for(Memory::MappedHost);
        let wide_planned = planned_bytes(&wide_chunks);
        assert_eq!(wide_est, (wide_count * wide_stride) as u64);
        assert_eq!(wide_planned, (wide_count * wide_field) as u64);
        assert!(wide_planned < wide_est);

        let (wide_progress, wide_obs) = StartupProgress::observed();
        let wide_phase = wide_progress.phase("Load weights", Some(wide_planned));
        unsafe {
            load_mapped_host_chunks(
                &wide_chunks,
                Path::new("fixture"),
                &wide_phase,
                2,
                2,
                &cancel,
                None,
                &[],
                &[],
            )
        }
        .unwrap();
        let wide_snap = wide_obs.snapshot().unwrap();
        assert_eq!(wide_snap.completed, wide_planned);
        assert_eq!(wide_snap.total, Some(wide_planned));
        for r in 0..wide_count {
            let src = r * wide_stride;
            let dst = r * wide_field;
            assert_eq!(
                unsafe { &wide_buf.as_slice()[dst..dst + wide_field] },
                &wide_blob[src..src + wide_field]
            );
        }
    }

    #[test]
    fn cgroup_constrained_memory_caps_device_staging_below_host_available() {
        // Host has 64 GiB available, but the process cgroup allows only 1 GiB.
        let host_avail = 64u64 << 30;
        let cgroup_avail = 1u64 << 30;
        let host_plan = choose_io_plan(1, 8, 0, Some(host_avail), 256 << 20, true);
        let cgroup_plan = choose_io_plan(1, 8, 0, Some(cgroup_avail), 256 << 20, true);

        let host_slots = device_staging_slots(host_plan, 32, host_plan.chunk_bytes, 0);
        let cgroup_slots =
            device_staging_slots(cgroup_plan, 32, cgroup_plan.chunk_bytes + 2 * BLOCK, 0);
        assert_eq!(host_slots, 15);
        assert!(host_slots * host_plan.chunk_bytes >= 120 << 20);
        assert_eq!(cgroup_plan.per_rank_budget, MIN_STAGING_BYTES);
        assert!(cgroup_slots * (cgroup_plan.chunk_bytes + 2 * BLOCK) <= MIN_STAGING_BYTES);

        // Verify the runtime memory helper delegates to `memory::host_ram_bytes()` (cgroup-clamped).
        assert_eq!(
            available_host_memory_bytes().is_some(),
            super::super::memory::host_ram_bytes().is_some()
        );
    }

    #[test]
    fn mapped_host_bounce_buffers_stay_within_budget_while_aligned_direct_stays_allocation_free() {
        let path = std::env::temp_dir().join(format!(
            "helios-host-bounce-budget-{}.bin",
            std::process::id()
        ));
        let data: Vec<u8> = (0..16 * BLOCK).map(|i| ((i * 41 + 3) % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let pinned = Arc::new(File::open(&path).unwrap());
        std::fs::remove_file(&path).unwrap();

        // 1 GiB effective memory, 1 rank, 8 CPUs -> 16 MiB budget.
        let plan_1r = choose_io_plan(1, 8, 0, Some(1u64 << 30), 64 << 20, false);
        assert_eq!(plan_1r.chunk_bytes, MAX_CHUNK);
        assert!(plan_1r.scratch_chunk_bytes + 2 * BLOCK <= plan_1r.per_rank_budget);
        assert_eq!(plan_1r.readers, 8);

        // Aligned direct-read spans keep full 8 MiB chunks and need 0 bounce slots.
        let mut aligned_chunks = Vec::new();
        push_span_chunks(
            &mut aligned_chunks,
            &pinned,
            0,
            0x1000_0000_0000,
            64 << 20,
            plan_1r.chunk_bytes,
            plan_1r.scratch_chunk_bytes,
            Memory::MappedHost,
            None,
            0,
        );
        assert!(aligned_chunks.iter().all(Chunk::can_read_direct_into_host));
        assert_eq!(aligned_chunks[0].nbytes, MAX_CHUNK);
        assert_eq!(host_scratch_slots(plan_1r, &aligned_chunks), 0);

        // Alignment-mismatched spans stay within the 16 MiB per-rank bounce budget (not 64 MiB).
        let mut mismatched_chunks = Vec::new();
        push_span_chunks(
            &mut mismatched_chunks,
            &pinned,
            137,
            0x1000_0000_0000 + 19,
            64 << 20,
            plan_1r.chunk_bytes,
            plan_1r.scratch_chunk_bytes,
            Memory::MappedHost,
            None,
            0,
        );
        assert!(mismatched_chunks.iter().all(|c| !c.can_read_direct_into_host()));
        let max_read_1r = mismatched_chunks
            .iter()
            .map(|c| c.read_range().2)
            .max()
            .unwrap();
        let slots_1r = host_scratch_slots(plan_1r, &mismatched_chunks);
        assert!(slots_1r >= 1 && slots_1r <= 2);
        assert!(slots_1r * max_read_1r <= plan_1r.per_rank_budget);

        // Across 4 ranks with 1 GiB effective memory, aggregate scratch stays within 16 MiB.
        let plan_4r = choose_io_plan(4, 32, 0, Some(1u64 << 30), 64 << 20, false);
        let mut mismatched_4r = Vec::new();
        push_span_chunks(
            &mut mismatched_4r,
            &pinned,
            137,
            0x1000_0000_0000 + 19,
            64 << 20,
            plan_4r.chunk_bytes,
            plan_4r.scratch_chunk_bytes,
            Memory::MappedHost,
            None,
            0,
        );
        let max_read_4r = mismatched_4r
            .iter()
            .map(|c| c.read_range().2)
            .max()
            .unwrap();
        let slots_4r = host_scratch_slots(plan_4r, &mismatched_4r);
        assert!(4 * slots_4r * max_read_4r <= MIN_STAGING_BYTES);

        // Exercise the pooled bounce path with 8 workers competing for 2 scratch slots.
        let mut dest = AlignedBuffer::new(16 * BLOCK).unwrap();
        dest.fill(0x5a);
        let mut run_chunks = Vec::new();
        push_span_chunks(
            &mut run_chunks,
            &pinned,
            137,
            dest.address as u64 + 19,
            12 * BLOCK + 53,
            4 * BLOCK,
            2 * BLOCK,
            Memory::MappedHost,
            None,
            0,
        );
        assert!(run_chunks.len() >= 6);
        let phase = StartupProgress::silent().phase("Load weights", None);
        let cancel = AtomicBool::new(false);
        unsafe {
            load_mapped_host_chunks(
                &run_chunks,
                Path::new("fixture"),
                &phase,
                8,
                2,
                &cancel,
                None,
                &[],
                &[],
            )
        }
        .unwrap();
        assert_eq!(
            unsafe { &dest.as_slice()[19..19 + 12 * BLOCK + 53] },
            &data[137..137 + 12 * BLOCK + 53]
        );
    }

    #[test]
    fn aligned_bounce_buffer_raw_reads_handle_first_use_growth_and_partial_final_block() {
        use std::io::Write as _;

        let total_len = 2 * BLOCK + 731;
        let data: Vec<u8> = (0..total_len).map(|i| ((i * 53 + 11) & 0xff) as u8).collect();
        let path = std::env::temp_dir().join(format!(
            "helios-raw-bounce-partial-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&data).unwrap();
            f.sync_all().unwrap();
        }
        let pinned = Arc::new(std::fs::File::open(&path).unwrap());
        let direct = crate::os::direct_reopen(&pinned).unwrap();

        let pool = BouncePool::new(1);
        let cancel = AtomicBool::new(false);

        // 1. First allocation: read unaligned 300-byte slice into fresh raw buffer.
        let chunk1 = Chunk {
            file: pinned.clone(),
            file_offset: 137,
            nbytes: 300,
            target: ChunkTarget::Contiguous {
                destination: 0,
                memory: Memory::MappedHost,
                scan_span: None,
                alloc_offset: 0,
            },
        };
        {
            let (_, _, read_len) = chunk1.read_range();
            let mut lease = pool.acquire(read_len, &cancel).unwrap().unwrap();
            let ptr = lease.as_mut_ptr();
            let cap = lease.len();
            let bytes = unsafe { chunk1.read_into_raw(&direct, ptr, cap) }.unwrap();
            assert_eq!(bytes, &data[137..437]);
        }

        // 2. Buffer growth: request a larger read that replaces the pooled buffer.
        let chunk2 = Chunk {
            file: pinned.clone(),
            file_offset: 100,
            nbytes: 6000,
            target: ChunkTarget::Contiguous {
                destination: 0,
                memory: Memory::MappedHost,
                scan_span: None,
                alloc_offset: 0,
            },
        };
        {
            let (_, _, read_len) = chunk2.read_range();
            let mut lease = pool.acquire(read_len, &cancel).unwrap().unwrap();
            let ptr = lease.as_mut_ptr();
            let cap = lease.len();
            let bytes = unsafe { chunk2.read_into_raw(&direct, ptr, cap) }.unwrap();
            assert_eq!(bytes, &data[100..6100]);
        }

        // 3. Partial final block at EOF: read_range() asks for a full 4 KiB block while only
        //    731 bytes remain in the file; only the filled 631-byte slice is exposed.
        let tail_offset = (2 * BLOCK + 100) as u64;
        let tail_len = 631;
        let chunk3 = Chunk {
            file: pinned.clone(),
            file_offset: tail_offset,
            nbytes: tail_len,
            target: ChunkTarget::Contiguous {
                destination: 0,
                memory: Memory::MappedHost,
                scan_span: None,
                alloc_offset: 0,
            },
        };
        {
            let (_, _, read_len) = chunk3.read_range();
            assert_eq!(read_len, BLOCK);
            let mut lease = pool.acquire(read_len, &cancel).unwrap().unwrap();
            let ptr = lease.as_mut_ptr();
            let cap = lease.len();
            let bytes = unsafe { chunk3.read_into_raw(&direct, ptr, cap) }.unwrap();
            assert_eq!(bytes, &data[tail_offset as usize..tail_offset as usize + tail_len]);
        }

        // 4. Reading 1 byte past the partial final block must fail with UnexpectedEof.
        let past_eof = Chunk {
            file: pinned,
            file_offset: tail_offset,
            nbytes: tail_len + 1,
            target: ChunkTarget::Contiguous {
                destination: 0,
                memory: Memory::MappedHost,
                scan_span: None,
                alloc_offset: 0,
            },
        };
        {
            let (_, _, read_len) = past_eof.read_range();
            let mut lease = pool.acquire(read_len, &cancel).unwrap().unwrap();
            let ptr = lease.as_mut_ptr();
            let cap = lease.len();
            let err = unsafe { past_eof.read_into_raw(&direct, ptr, cap) }.unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn coalesce_strided_chunks_appends_fields_in_place_with_exact_offsets() {
        let path = std::env::temp_dir().join(format!(
            "helios-coalesce-inplace-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; 2 * BLOCK]).unwrap();
        let file = Arc::new(std::fs::File::open(&path).unwrap());

        let count = 2048usize;
        let stride = 512usize;
        let field_len = 256usize;
        let mut chunks = Vec::with_capacity(count);
        for i in 0..count {
            chunks.push(Chunk {
                file: file.clone(),
                file_offset: (i * stride) as u64,
                nbytes: field_len,
                target: ChunkTarget::Contiguous {
                    destination: 0x1000_0000 + (i * field_len) as u64,
                    memory: Memory::MappedHost,
                    scan_span: None,
                    alloc_offset: i * field_len,
                },
            });
        }
        let merged = coalesce_strided_chunks(chunks, 2 << 20);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].file_offset, 0);
        assert_eq!(merged[0].nbytes, (count - 1) * stride + field_len);
        match &merged[0].target {
            ChunkTarget::Strided {
                record_stride,
                record_count,
                fields,
            } => {
                assert_eq!(*record_stride, 0);
                assert_eq!(*record_count, 1);
                assert_eq!(fields.len(), count);
                for (i, field) in fields.iter().enumerate() {
                    assert_eq!(field.source_offset, i * stride);
                    assert_eq!(field.destination_base, 0x1000_0000 + (i * field_len) as u64);
                    assert_eq!(field.alloc_offset_base, i * field_len);
                    assert_eq!(field.nbytes, field_len);
                    assert_eq!(field.inner_count, 1);
                }
            }
            _ => panic!("expected coalesced strided chunk"),
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bounce_pool_cancel_wakes_saturated_waiter_and_blocks_post_cancel_grants() {
        use std::io::Write as _;

        // 1. Saturated pool: cancel() wakes a waiter while the sole lease is still held.
        let pool = BouncePool::new(1);
        let cancel = AtomicBool::new(false);
        let held_lease = pool.acquire(BLOCK, &cancel).unwrap().unwrap();
        let waiter_entered = AtomicBool::new(false);
        let waiter_done = AtomicBool::new(false);

        thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                waiter_entered.store(true, Ordering::Release);
                let result = pool.acquire(BLOCK, &cancel).unwrap();
                waiter_done.store(true, Ordering::Release);
                assert!(result.is_none(), "cancelled waiter must not receive a lease");
            });
            while !waiter_entered.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            // Give the waiter a moment to enter `ready.wait`, then cancel without returning
            // `held_lease` so only the mutex-synchronized `cancel()` can wake it.
            thread::sleep(std::time::Duration::from_millis(15));
            cancel.store(true, Ordering::Release);
            pool.cancel();
            waiter.join().unwrap();
            assert!(waiter_done.load(Ordering::Acquire));
        });

        // 2. Returning the lease populates `state.free`, yet post-cancel `acquire` must still
        //    refuse to grant it.
        drop(held_lease);
        assert!(
            pool.acquire(BLOCK, &cancel).unwrap().is_none(),
            "free buffer must not be granted after cancellation"
        );

        // 3. End-to-end saturated bounce-pool error case in `load_mapped_host_chunks`:
        //    scratch_slots = 1 with 3 readers where one chunk errors past EOF.
        let path = std::env::temp_dir().join(format!(
            "helios-bounce-cancel-e2e-{}.bin",
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&vec![0x7cu8; 2 * BLOCK]).unwrap();
            f.sync_all().unwrap();
        }
        let pinned = Arc::new(std::fs::File::open(&path).unwrap());
        let mut dest = AlignedBuffer::new(4 * BLOCK).unwrap();
        dest.fill(0);
        let chunks = vec![
            // Valid unaligned chunk requiring bounce slot 0.
            Chunk {
                file: pinned.clone(),
                file_offset: 137,
                nbytes: BLOCK,
                target: ChunkTarget::Contiguous {
                    destination: dest.address as u64 + 19,
                    memory: Memory::MappedHost,
                    scan_span: None,
                    alloc_offset: 19,
                },
            },
            // Second valid unaligned chunk competing for the same single bounce slot.
            Chunk {
                file: pinned.clone(),
                file_offset: 200,
                nbytes: BLOCK,
                target: ChunkTarget::Contiguous {
                    destination: dest.address as u64 + 2 * BLOCK as u64 + 19,
                    memory: Memory::MappedHost,
                    scan_span: None,
                    alloc_offset: 2 * BLOCK + 19,
                },
            },
            // Direct-aligned chunk past EOF -> guaranteed I/O error triggering bounce_pool.cancel().
            Chunk {
                file: pinned,
                file_offset: (4 * BLOCK) as u64,
                nbytes: BLOCK,
                target: ChunkTarget::Contiguous {
                    destination: dest.address as u64 + 3 * BLOCK as u64,
                    memory: Memory::MappedHost,
                    scan_span: None,
                    alloc_offset: 3 * BLOCK,
                },
            },
        ];
        let phase = StartupProgress::silent().phase("Load weights", None);
        let cancel = AtomicBool::new(false);
        let err = unsafe {
            load_mapped_host_chunks(&chunks, &path, &phase, 3, 1, &cancel, None, &[], &[])
        }
        .unwrap_err();
        assert!(
            err.to_string().contains("short model payload read")
                || err.to_string().contains("read "),
            "unexpected error: {err}"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn host_payload_unready_scan_flags_unready_pointers_without_polluting_peer_flags() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("flare-unready-scan-{}.bin", std::process::id()));
        let peer_addr = 0x5_0000_0000u64;
        let unready_addr = 0x9_0000_0000u64;
        let mut file_bytes = vec![0u8; 2 * BLOCK];
        // Chunk 0 (alloc 0) contains an 8-byte aligned pointer into `unready_intervals`.
        file_bytes[16..24].copy_from_slice(&(unready_addr + 64).to_le_bytes());
        // Chunk 1 (alloc 1) contains an 8-byte aligned pointer into `peer_intervals`.
        file_bytes[BLOCK + 32..BLOCK + 40].copy_from_slice(&(peer_addr + 128).to_le_bytes());
        std::fs::write(&path, &file_bytes).unwrap();

        let pinned = Arc::new(std::fs::File::open(&path).unwrap());
        let mut dest0 = AlignedBuffer::new(BLOCK).unwrap();
        let mut dest1 = AlignedBuffer::new(BLOCK).unwrap();
        dest0.fill(0);
        dest1.fill(0);
        let span0 = (dest0.address as u64, dest0.address as u64 + BLOCK as u64);
        let span1 = (dest1.address as u64, dest1.address as u64 + BLOCK as u64);
        let chunks = vec![
            Chunk {
                file: pinned.clone(),
                file_offset: 0,
                nbytes: BLOCK,
                target: ChunkTarget::Contiguous {
                    destination: dest0.address as u64,
                    memory: Memory::MappedHost,
                    scan_span: Some(0),
                    alloc_offset: 0,
                },
            },
            Chunk {
                file: pinned,
                file_offset: BLOCK as u64,
                nbytes: BLOCK,
                target: ChunkTarget::Contiguous {
                    destination: dest1.address as u64,
                    memory: Memory::MappedHost,
                    scan_span: Some(1),
                    alloc_offset: 0,
                },
            },
        ];
        let phase = StartupProgress::silent().phase("Load weights", None);
        let cancel = AtomicBool::new(false);
        let scanned = unsafe {
            load_mapped_host_chunks_with_unready(
                &chunks,
                &path,
                &phase,
                2,
                1,
                &cancel,
                None,
                &[(peer_addr, peer_addr + 4096)],
                &[(unready_addr, unready_addr + 4096)],
                &[span0, span1],
            )
        }
        .unwrap();
        assert_eq!(scanned.peer_spans, vec![span1]);
        assert_eq!(scanned.unready_spans, vec![span0]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn weight_role_spans_skip_pointer_scan_while_sibling_initial_state_spans_stay_exact() {
        use super::super::format::{Allocation, Source};

        let dir = std::env::temp_dir();
        let path = dir.join(format!("flare-span-scan-{}.bin", std::process::id()));
        let peer_addr = 0x5_0000_0000u64;
        let unready_addr = 0x9_0000_0000u64;
        let slab_addr = 0x8_0000_0000u64;
        // 3 spans inside one slab:
        // - [0, 4096): authenticated Weights payload containing coincidental VA bit patterns.
        // - [4096, 4144): 48-byte InitialState KV pointer table.
        // - [8192, 8224): 32-byte InitialState peer pointer table.
        let mut file_bytes = vec![0u8; 3 * BLOCK];
        file_bytes[16..24].copy_from_slice(&(unready_addr + 64).to_le_bytes());
        file_bytes[24..32].copy_from_slice(&(peer_addr + 128).to_le_bytes());
        file_bytes[BLOCK..BLOCK + 8].copy_from_slice(&unready_addr.to_le_bytes());
        file_bytes[2 * BLOCK..2 * BLOCK + 8].copy_from_slice(&(peer_addr + 64).to_le_bytes());
        std::fs::write(&path, &file_bytes).unwrap();
        let payload_file = PayloadFile::new(
            Arc::new(std::fs::File::open(&path).unwrap()),
            0,
            file_bytes.len() as u64,
        );

        struct OneFile(PayloadFile);
        impl Files for OneFile {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                Ok(&core.resources[key])
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                Ok((&self.0, span.offset))
            }
            fn read(&self, _: &Core, _: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _: &Core, _: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn resource_reader<'a>(
                &'a self,
                _: &Core,
                _: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
            fn path(&self) -> &Path {
                Path::new("one-file")
            }
            fn source_index(&self, _: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _: &wire::Span) -> Result<std::path::PathBuf> {
                unreachable!()
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _: &Core) -> Result<()> {
                Ok(())
            }
        }

        let mut resources = std::collections::HashMap::new();
        resources.insert(
            "w".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: BLOCK as u64,
            },
        );
        resources.insert(
            "kv_tbl".into(),
            wire::Span {
                filename: String::new(),
                offset: BLOCK as u64,
                nbytes: 48,
            },
        );
        resources.insert(
            "peer_tbl".into(),
            wire::Span {
                filename: String::new(),
                offset: (2 * BLOCK) as u64,
                nbytes: 32,
            },
        );
        let core = Core {
            resources,
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "slab".into(),
                nbytes: 4 * BLOCK,
                alignment: BLOCK,
                file: None,
                data_spans: vec![[0, BLOCK], [BLOCK, 48], [2 * BLOCK, 32]],
                sources: vec![
                    Source {
                        resource: "w".into(),
                        offset: 0,
                        nbytes: BLOCK as u64,
                        is_weight_payload: true,
                    },
                    Source {
                        resource: "kv_tbl".into(),
                        offset: 0,
                        nbytes: 48,
                        is_weight_payload: false,
                    },
                    Source {
                        resource: "peer_tbl".into(),
                        offset: 0,
                        nbytes: 32,
                        is_weight_payload: false,
                    },
                ],
                relocations: vec![],
                address: Some(slab_addr),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Default::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };

        let mut dest = AlignedBuffer::new(4 * BLOCK).unwrap();
        dest.fill(0);
        let host_base = dest.address as u64;
        let files = OneFile(payload_file);
        let (chunks, scan_spans) = collect_tier_chunks_for_addresses_with_scratch(
            |_| host_base,
            &files,
            &core,
            MAX_CHUNK,
            MAX_CHUNK,
            Memory::MappedHost,
        )
        .unwrap();
        // Only the two InitialState spans are registered; the Weights span is excluded.
        assert_eq!(
            scan_spans,
            vec![
                (host_base + BLOCK as u64, host_base + BLOCK as u64 + 48),
                (
                    host_base + (2 * BLOCK) as u64,
                    host_base + (2 * BLOCK) as u64 + 32,
                ),
            ]
        );
        let phase = StartupProgress::silent().phase("Load weights", None);
        let cancel = AtomicBool::new(false);
        let scanned = unsafe {
            load_mapped_host_chunks_with_unready(
                &chunks,
                &path,
                &phase,
                1,
                1,
                &cancel,
                None,
                &[(peer_addr, peer_addr + 4096)],
                &[(unready_addr, unready_addr + 4096)],
                &scan_spans,
            )
        }
        .unwrap();
        assert_eq!(
            scanned.unready_spans,
            vec![(host_base + BLOCK as u64, host_base + BLOCK as u64 + 48)]
        );
        assert_eq!(
            scanned.peer_spans,
            vec![(
                host_base + (2 * BLOCK) as u64,
                host_base + (2 * BLOCK) as u64 + 32,
            )]
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unaligned_span_split_across_staged_limit_detects_boundary_straddling_pointers() {
        use super::super::format::{Allocation, Source};

        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "flare-unaligned-split-scan-{}.bin",
            std::process::id()
        ));
        let peer_addr = 0x5_0000_0000u64;
        let unready_addr = 0x9_0000_0000u64;
        let slab_addr = 0x10_0000_0000u64;

        // Two unaligned non-weight spans, each 2 * BLOCK long, split at `staged_limit = BLOCK`:
        // - Span 0 at alloc_offset = 4 (`4 % 8 != 0`), file_offset = 0:
        //   without 8-byte split alignment, the split at `alloc_offset + BLOCK = 4100` bisects
        //   the 8-byte-aligned pointer at allocation offset `BLOCK` (`[4096, 4104)`).
        // - Span 1 at alloc_offset = 3 * BLOCK + 3 (`3 % 8 != 0`), file_offset = 2 * BLOCK:
        //   without 8-byte split alignment, the split at `4 * BLOCK + 3` bisects the
        //   8-byte-aligned pointer at allocation offset `4 * BLOCK` (`[16384, 16392)`).
        let unready_alloc_offset = 4usize;
        let peer_alloc_offset = 3 * BLOCK + 3;
        let span_len = 2 * BLOCK;
        let mut file_bytes = vec![0u8; 4 * BLOCK];
        // Pointer at allocation offset `BLOCK` => span-relative offset `BLOCK - 4` in file [0..2*BLOCK).
        let unready_ptr_file_off = BLOCK - unready_alloc_offset;
        file_bytes[unready_ptr_file_off..unready_ptr_file_off + 8]
            .copy_from_slice(&(unready_addr + 64).to_le_bytes());
        // Pointer at allocation offset `4 * BLOCK` => span-relative offset `BLOCK - 3` in file [2*BLOCK..4*BLOCK).
        let peer_ptr_file_off = 2 * BLOCK + (BLOCK - (peer_alloc_offset % BLOCK));
        file_bytes[peer_ptr_file_off..peer_ptr_file_off + 8]
            .copy_from_slice(&(peer_addr + 128).to_le_bytes());
        std::fs::write(&path, &file_bytes).unwrap();

        let payload_file = PayloadFile::new(
            Arc::new(std::fs::File::open(&path).unwrap()),
            0,
            file_bytes.len() as u64,
        );

        struct OneFile(PayloadFile);
        impl Files for OneFile {
            fn span<'a>(&self, core: &'a Core, key: &str) -> Result<&'a wire::Span> {
                Ok(&core.resources[key])
            }
            fn source(&self, span: &wire::Span) -> Result<(&PayloadFile, u64)> {
                Ok((&self.0, span.offset))
            }
            fn read(&self, _: &Core, _: &str) -> Result<Vec<u8>> {
                unreachable!()
            }
            fn records<'a>(&'a self, _: &Core, _: &str) -> Result<RecordReader<'a>> {
                unreachable!()
            }
            fn resource_reader<'a>(
                &'a self,
                _: &Core,
                _: &str,
            ) -> Result<Box<dyn std::io::Read + 'a>> {
                unreachable!()
            }
            fn path(&self) -> &Path {
                Path::new("one-file")
            }
            fn source_index(&self, _: &wire::Span) -> Result<usize> {
                Ok(0)
            }
            fn asset_path(&self, _: &wire::Span) -> Result<std::path::PathBuf> {
                unreachable!()
            }
            fn release_page_cache(&self) {}
            fn retained_files(&self) -> Result<Vec<Arc<File>>> {
                Ok(vec![])
            }
            fn direct_files(&self) -> Box<dyn Iterator<Item = Result<Arc<File>>> + '_> {
                Box::new(std::iter::empty())
            }
            fn validate(&self, _: &Core) -> Result<()> {
                Ok(())
            }
        }

        let mut resources = std::collections::HashMap::new();
        resources.insert(
            "unready_tbl".into(),
            wire::Span {
                filename: String::new(),
                offset: 0,
                nbytes: span_len as u64,
            },
        );
        resources.insert(
            "peer_tbl".into(),
            wire::Span {
                filename: String::new(),
                offset: (2 * BLOCK) as u64,
                nbytes: span_len as u64,
            },
        );
        let core = Core {
            resources,
            architecture: [12, 0],
            allocations: vec![Allocation {
                name: "slab".into(),
                nbytes: 6 * BLOCK,
                alignment: BLOCK,
                file: None,
                data_spans: vec![
                    [unready_alloc_offset, span_len],
                    [peer_alloc_offset, span_len],
                ],
                sources: vec![
                    Source {
                        resource: "unready_tbl".into(),
                        offset: 0,
                        nbytes: span_len as u64,
                        is_weight_payload: false,
                    },
                    Source {
                        resource: "peer_tbl".into(),
                        offset: 0,
                        nbytes: span_len as u64,
                        is_weight_payload: false,
                    },
                ],
                relocations: vec![],
                address: Some(slab_addr),
                memory: Memory::MappedHost,
                sizing: None,
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Default::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };

        let mut dest = AlignedBuffer::new(6 * BLOCK).unwrap();
        dest.fill(0);
        let host_base = dest.address as u64;
        let files = OneFile(payload_file);
        let (chunks, scan_spans) = collect_tier_chunks_for_addresses_with_scratch(
            |_| host_base,
            &files,
            &core,
            BLOCK,
            BLOCK,
            Memory::MappedHost,
        )
        .unwrap();

        // Both spans must split into multiple chunks with 8-byte-aligned interior boundaries.
        for span_idx in 0..2 {
            let span_chunks: Vec<(usize, usize)> = chunks
                .iter()
                .filter_map(|c| match c.target {
                    ChunkTarget::Contiguous {
                        scan_span: Some(idx),
                        alloc_offset,
                        ..
                    } if idx == span_idx => Some((alloc_offset, c.nbytes)),
                    _ => None,
                })
                .collect();
            assert!(
                span_chunks.len() >= 2,
                "expected span {span_idx} to split across staged_limit",
            );
            for (alloc_offset, nbytes) in &span_chunks[..span_chunks.len() - 1] {
                assert_eq!(
                    (alloc_offset + nbytes) % 8,
                    0,
                    "interior split boundary must be 8-byte aligned",
                );
            }
        }

        let phase = StartupProgress::silent().phase("Load weights", None);
        let cancel = AtomicBool::new(false);
        let scanned = unsafe {
            load_mapped_host_chunks_with_unready(
                &chunks,
                &path,
                &phase,
                1,
                1,
                &cancel,
                None,
                &[(peer_addr, peer_addr + 4096)],
                &[(unready_addr, unready_addr + 4096)],
                &scan_spans,
            )
        }
        .unwrap();
        assert_eq!(
            scanned.unready_spans,
            vec![(
                host_base + unready_alloc_offset as u64,
                host_base + (unready_alloc_offset + span_len) as u64,
            )]
        );
        assert_eq!(
            scanned.peer_spans,
            vec![(
                host_base + peer_alloc_offset as u64,
                host_base + (peer_alloc_offset + span_len) as u64,
            )]
        );
        assert_eq!(
            unsafe {
                &dest.as_slice()[unready_alloc_offset..unready_alloc_offset + span_len]
            },
            &file_bytes[..span_len]
        );
        assert_eq!(
            unsafe { &dest.as_slice()[peer_alloc_offset..peer_alloc_offset + span_len] },
            &file_bytes[2 * BLOCK..4 * BLOCK]
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn narrow_2d_device_bounce_heuristics_and_d2d_descriptor() {
        let make_field = |memory, nbytes, inner_count, inner_source_stride| StridedChunkField {
            destination_base: 0x2000,
            destination_stride: 288,
            source_offset: 0,
            nbytes,
            inner_count,
            inner_source_stride,
            inner_destination_stride: 288,
            memory,
            scan_span: None,
            alloc_offset_base: 0,
        };

        // Narrow device 2D (record_count > 1 or inner_count > 1) triggers bounce staging on
        // discrete GPUs.
        assert!(field_has_narrow_2d_copy(
            1,
            &make_field(Memory::Device, 96, 5120, 96),
            false,
        ));
        assert!(field_has_narrow_2d_copy(
            4,
            &make_field(Memory::Device, 192, 1, 0),
            false,
        ));
        assert!(field_has_narrow_2d_copy(
            4,
            &make_field(Memory::Device, 64, 1, 0),
            false,
        ));
        assert!(field_has_narrow_2d_copy(
            4,
            &make_field(Memory::Device, 128, 1, 0),
            false,
        ));
        // 1D contiguous, wide >= 256 B, or MappedHost do not trigger device bounce staging.
        assert!(!field_has_narrow_2d_copy(
            1,
            &make_field(Memory::Device, 96, 1, 0),
            false,
        ));
        assert!(!field_has_narrow_2d_copy(
            4,
            &make_field(Memory::Device, 256, 1, 0),
            false,
        ));
        assert!(!field_has_narrow_2d_copy(
            1,
            &make_field(Memory::Device, 491_520, 5, 491_520),
            false,
        ));
        assert!(!field_has_narrow_2d_copy(
            4,
            &make_field(Memory::MappedHost, 96, 5120, 96),
            false,
        ));

        // Dense chunk chooses whole-chunk bounce.
        let dense_fields = vec![
            make_field(Memory::Device, 491_520, 1, 0),
            make_field(Memory::Device, 491_520, 1, 0),
            make_field(Memory::Device, 96, 5120, 96),
        ];
        assert!(chunk_uses_whole_bounce(
            3 * 491_520 * 5,
            3 * 491_520,
            5,
            &dense_fields
        ));

        // Single narrow 3D field in a sparse chunk stays on per-field bounce on discrete GPUs.
        let sparse_3d_fields = vec![make_field(Memory::Device, 96, 4, 128)];
        assert!(!chunk_uses_whole_bounce(16384, 8192, 2, &sparse_3d_fields));
        assert_eq!(
            chunk_device_bounce_bytes(16384, 8192, 2, &sparse_3d_fields, false),
            (3 * 128 + 96, false)
        );

        // Multi-field sparse chunks whose per-field H2D spans meet or exceed chunk_nbytes
        // choose whole-chunk bounce on discrete GPUs instead of amplifying PCIe H2D traffic.
        let multi_narrow_2d = vec![
            make_field(Memory::Device, 96, 1, 0),
            make_field(Memory::Device, 96, 1, 0),
        ];
        assert!(chunk_uses_whole_bounce(
            2_044_192,
            4000,
            512,
            &multi_narrow_2d
        ));
        let narrow_plus_wide = vec![
            make_field(Memory::Device, 96, 1, 0),
            make_field(Memory::Device, 512, 1, 0),
        ];
        assert!(chunk_uses_whole_bounce(
            512 * 4096,
            4096,
            512,
            &narrow_plus_wide
        ));
        let overlapping_narrow_3d = vec![
            make_field(Memory::Device, 96, 16, 256),
            make_field(Memory::Device, 96, 16, 256),
        ];
        assert!(chunk_uses_whole_bounce(
            16384,
            4096,
            4,
            &overlapping_narrow_3d
        ));

        let path = std::env::temp_dir().join(format!(
            "flare-bounce-heuristic-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; BLOCK]).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        let wide_chunk = Chunk {
            file: Arc::clone(&file),
            file_offset: 0,
            nbytes: 4096,
            target: ChunkTarget::Strided {
                record_stride: 1024,
                record_count: 4,
                fields: vec![make_field(Memory::Device, 512, 1, 0)],
            },
        };
        assert_eq!(required_device_bounce_bytes(&[wide_chunk], false), 0);

        // Sparse-only plans size the bounce buffer to the exact maximum narrow field span.
        let sparse_3d_chunk = Chunk {
            file: Arc::clone(&file),
            file_offset: 0,
            nbytes: 16384,
            target: ChunkTarget::Strided {
                record_stride: 8192,
                record_count: 2,
                fields: sparse_3d_fields,
            },
        };
        assert_eq!(required_device_bounce_bytes(&[sparse_3d_chunk], false), 480);

        let sparse_2d_chunk = Chunk {
            file: Arc::clone(&file),
            file_offset: 0,
            nbytes: 8192,
            target: ChunkTarget::Strided {
                record_stride: 2048,
                record_count: 4,
                fields: vec![make_field(Memory::Device, 96, 1, 0)],
            },
        };
        assert_eq!(
            required_device_bounce_bytes(&[sparse_2d_chunk], false),
            3 * 2048 + 96
        );

        let whole_bounce_chunk = Chunk {
            file,
            file_offset: 0,
            nbytes: 8192,
            target: ChunkTarget::Strided {
                record_stride: 2048,
                record_count: 4,
                fields: vec![
                    make_field(Memory::Device, 96, 1, 0),
                    make_field(Memory::Device, 96, 1, 0),
                ],
            },
        };
        assert_eq!(
            required_device_bounce_bytes(&[whole_bounce_chunk], false),
            8192
        );

        let copy = strided_copy_2d(CopySource::Device(0x1000), 96, 0x2000, 288, 96, 5120);
        assert_eq!(copy.src_memory_type, CU_MEMORYTYPE_DEVICE);
        assert_eq!(copy.dst_memory_type, CU_MEMORYTYPE_DEVICE);
        assert_eq!(copy.src_device, 0x1000);
        assert!(copy.src_host.is_null());
        assert_eq!(copy.dst_device, 0x2000);
        assert_eq!(copy.src_pitch, 96);
        assert_eq!(copy.dst_pitch, 288);
        assert_eq!(copy.width_in_bytes, 96);
        assert_eq!(copy.height, 5120);
    }

    #[test]
    fn unified_memory_narrow_bounce_gate_skips_fast_widths_and_sparse_chunks() {
        let make_field = |nbytes, inner_count, inner_source_stride| StridedChunkField {
            destination_base: 0x2000,
            destination_stride: 288,
            source_offset: 0,
            nbytes,
            inner_count,
            inner_source_stride,
            inner_destination_stride: 288,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        };

        // Unified memory skips fast direct-H2D widths (64 B, 128 B, >= 256 B) and keeps slow
        // narrow widths (48 B, 96 B, 160 B, 192 B).
        for fast_width in [64, 128, 256, 512] {
            assert!(
                !field_has_narrow_2d_copy(4, &make_field(fast_width, 1, 0), true),
                "width {fast_width} should stay on direct H2D on unified memory"
            );
        }
        for slow_width in [32, 48, 96, 160, 192] {
            assert!(
                field_has_narrow_2d_copy(4, &make_field(slow_width, 1, 0), true),
                "width {slow_width} should remain eligible on unified memory"
            );
        }

        // Dense 96 B and 192 B chunks remain whole-chunk bounced on unified memory.
        let dense_96 = vec![
            make_field(491_520, 1, 0),
            make_field(491_520, 1, 0),
            make_field(96, 5120, 96),
        ];
        assert_eq!(
            chunk_device_bounce_bytes(3 * 491_520 * 5, 3 * 491_520, 5, &dense_96, true),
            (3 * 491_520 * 5, true)
        );
        let dense_192 = vec![make_field(192, 5120, 192)];
        assert_eq!(
            chunk_device_bounce_bytes(192 * 5120, 192 * 5120, 1, &dense_192, true),
            (192 * 5120, true)
        );

        // Dense 64 B and 128 B chunks stay on direct H2D on unified memory.
        let dense_64 = vec![make_field(64, 5120, 64)];
        assert_eq!(
            chunk_device_bounce_bytes(64 * 5120, 64 * 5120, 1, &dense_64, true),
            (0, false)
        );
        let dense_128 = vec![make_field(128, 5120, 128)];
        assert_eq!(
            chunk_device_bounce_bytes(128 * 5120, 128 * 5120, 1, &dense_128, true),
            (0, false)
        );

        // Dense chunks mixing an eligible narrow width (96 B) with a 128 B sibling qualify for
        // whole-chunk bounce at chunk scope, whereas chunks with only 64/128 B fields do not.
        let mixed_96_128 = vec![make_field(96, 5120, 96), make_field(128, 5120, 128)];
        assert_eq!(
            chunk_device_bounce_bytes(224 * 5120, 224 * 5120, 1, &mixed_96_128, true),
            (224 * 5120, true)
        );
        let fast_64_128 = vec![make_field(64, 5120, 64), make_field(128, 5120, 128)];
        assert_eq!(
            chunk_device_bounce_bytes(192 * 5120, 192 * 5120, 1, &fast_64_128, true),
            (0, false)
        );

        // Sparse 96 B chunks (single-field and multi-field) stay on direct H2D on unified memory,
        // even when per-field spans would exceed chunk_nbytes.
        let sparse_single = vec![make_field(96, 1, 0)];
        assert_eq!(
            chunk_device_bounce_bytes(8192, 2048, 4, &sparse_single, true),
            (0, false)
        );
        let sparse_multi = vec![make_field(96, 1, 0), make_field(96, 1, 0)];
        assert_eq!(
            chunk_device_bounce_bytes(8192, 2048, 4, &sparse_multi, true),
            (0, false)
        );
        let sparse_3d = vec![make_field(96, 4, 128)];
        assert_eq!(
            chunk_device_bounce_bytes(16384, 8192, 2, &sparse_3d, true),
            (0, false)
        );

        // A unified-memory plan with only 64/128 B or sparse chunks allocates zero bounce bytes.
        let path = std::env::temp_dir().join(format!(
            "flare-unified-gate-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, vec![0u8; BLOCK]).unwrap();
        let file = Arc::new(File::open(&path).unwrap());
        let _ = std::fs::remove_file(&path);
        let chunks = vec![
            Chunk {
                file: Arc::clone(&file),
                file_offset: 0,
                nbytes: 128 * 5120,
                target: ChunkTarget::Strided {
                    record_stride: 128 * 5120,
                    record_count: 1,
                    fields: dense_128,
                },
            },
            Chunk {
                file: Arc::clone(&file),
                file_offset: 0,
                nbytes: 8192,
                target: ChunkTarget::Strided {
                    record_stride: 2048,
                    record_count: 4,
                    fields: sparse_multi,
                },
            },
        ];
        assert_eq!(required_device_bounce_bytes(&chunks, true), 0);
        assert_eq!(required_device_bounce_bytes(&chunks, false), 128 * 5120);
    }

    #[test]
    fn unified_memory_staging_budget_accounts_for_device_bounce() {
        // Tight 16 MiB cgroup/RAM cap at 1 rank: unified memory counts pinned host slots and
        // the temporary device bounce buffer against the same per-rank physical DRAM budget.
        let tight_plan = choose_io_plan(1, 8, 0, Some(1u64 << 30), 256 << 20, true);
        let tight_chunk_size = tight_plan.chunk_bytes + 2 * BLOCK;
        let tight_bounce = tight_plan.chunk_bytes;
        assert_eq!(tight_plan.per_rank_budget, MIN_STAGING_BYTES);

        let discrete_slots = device_staging_slots(tight_plan, 32, tight_chunk_size, 0);
        let unified_bounce =
            effective_device_bounce_bytes(tight_plan, tight_chunk_size, tight_bounce, true);
        let unified_slots = device_staging_slots(tight_plan, 32, tight_chunk_size, unified_bounce);
        assert_eq!(discrete_slots, 2);
        assert_eq!(unified_bounce, tight_bounce);
        assert_eq!(unified_slots, 1);
        assert!(unified_slots * tight_chunk_size + unified_bounce <= tight_plan.per_rank_budget);

        // Full 128 MiB cap at 1 rank with unaligned 8 MiB chunks and an 8 MiB bounce buffer.
        let full_plan = choose_io_plan(1, 8, 0, Some(64u64 << 30), 256 << 20, true);
        let full_chunk_size = full_plan.chunk_bytes + 2 * BLOCK;
        let full_bounce = full_plan.chunk_bytes;
        let full_discrete = device_staging_slots(full_plan, 32, full_chunk_size, 0);
        let full_unified_bounce =
            effective_device_bounce_bytes(full_plan, full_chunk_size, full_bounce, true);
        let full_unified =
            device_staging_slots(full_plan, 32, full_chunk_size, full_unified_bounce);
        assert_eq!(full_discrete, 15);
        assert_eq!(full_unified, 14);
        assert!(full_unified * full_chunk_size + full_unified_bounce <= full_plan.per_rank_budget);

        // If a single host slot plus bounce would exceed a tiny unified budget, bounce is omitted.
        let tiny_plan = IoPlan {
            chunk_bytes: 16 * BLOCK,
            scratch_chunk_bytes: 16 * BLOCK,
            readers: 1,
            slots: 1,
            per_rank_budget: 20 * BLOCK,
        };
        assert_eq!(
            effective_device_bounce_bytes(tiny_plan, 18 * BLOCK, 8 * BLOCK, true),
            0
        );
        assert_eq!(
            effective_device_bounce_bytes(tiny_plan, 18 * BLOCK, 8 * BLOCK, false),
            8 * BLOCK
        );
    }

    #[test]
    fn live_cuda_narrow_strided_device_bounce_preserves_dense_and_sparse_bytes() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Driver::load().expect("load CUDA driver");
        unsafe { driver.check("cuInit", (driver.init)(0)) }.expect("cuInit");
        let mut device = 0i32;
        unsafe { driver.check("cuDeviceGet", (driver.device)(&mut device, 0)) }
            .expect("cuDeviceGet");
        let mut ctx = null_mut();
        unsafe {
            driver.check(
                "cuDevicePrimaryCtxRetain",
                (driver.primary_ctx_retain)(&mut ctx, device),
            )
        }
        .expect("retain primary ctx");
        unsafe { driver.check("cuCtxSetCurrent", (driver.context_set)(ctx)) }
            .expect("set current ctx");

        // Build a payload file exercising all four narrow-bounce CUDA upload paths:
        // 1. Dense 3-record chunk: 512 B wide 2D + 96x16 narrow 3D (whole-bounce D2D 2D + 3D).
        // 2. Sparse 2-record 2D chunk: record_stride = 4096, single 96 B narrow 2D field.
        // 3. Sparse 2-record 3D chunk at an unaligned file offset (skip = 64): record_stride = 8192,
        //    96x4 narrow 3D field (inner_source_stride = 128) + 512 B wide 2D field (direct H2D).
        // 4. Dense 1-record chunk: 512 B 1D field (cuMemcpyAsync D2D) + 96x16 narrow 3D field.
        let dense_rec_stride = 512 + 96 * 16; // 2048 bytes
        let dense_records = 3usize;
        let dense_bytes = dense_rec_stride * dense_records; // 6144 bytes
        let sparse_2d_offset = dense_bytes.next_multiple_of(BLOCK); // 8192
        let sparse_2d_rec_stride = 4096usize;
        let sparse_2d_records = 2usize;
        let sparse_2d_bytes = sparse_2d_rec_stride * sparse_2d_records; // 8192 bytes
        let sparse_3d_offset = (sparse_2d_offset + sparse_2d_bytes).next_multiple_of(BLOCK) + 64;
        let sparse_3d_rec_stride = 8192usize;
        let sparse_3d_records = 2usize;
        let sparse_3d_bytes = sparse_3d_rec_stride * sparse_3d_records; // 16384 bytes
        let dense_1d_offset = (sparse_3d_offset + sparse_3d_bytes).next_multiple_of(BLOCK);
        let dense_1d_bytes = dense_rec_stride; // 2048 bytes (1 record)
        let total_file_bytes = (dense_1d_offset + dense_1d_bytes).next_multiple_of(BLOCK);
        let payload: Vec<u8> = (0..total_file_bytes)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xff) as u8)
            .collect();

        let path = std::env::temp_dir().join(format!(
            "flare-cuda-narrow-bounce-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &payload).unwrap();
        let file = Arc::new(File::open(&path).unwrap());

        let wide_dst_stride = 1024usize;
        let wide_dst_len = dense_records * wide_dst_stride;
        let narrow_inner_dst_stride = 288usize;
        let narrow_rec_dst_stride = 16 * narrow_inner_dst_stride;
        let narrow_dst_len = dense_records * narrow_rec_dst_stride;
        let sparse_2d_dst_stride = 288usize;
        let sparse_2d_dst_len = sparse_2d_records * sparse_2d_dst_stride;
        let sparse_3d_inner_dst_stride = 256usize;
        let sparse_3d_rec_dst_stride = 4 * sparse_3d_inner_dst_stride;
        let sparse_3d_dst_len = sparse_3d_records * sparse_3d_rec_dst_stride;
        let sparse_3d_wide_dst_stride = 768usize;
        let sparse_3d_wide_dst_len = sparse_3d_records * sparse_3d_wide_dst_stride;
        let dense_1d_wide_dst_len = 768usize;
        let dense_1d_narrow_dst_len = narrow_rec_dst_stride;
        let total_dst = wide_dst_len
            + narrow_dst_len
            + sparse_2d_dst_len
            + sparse_3d_dst_len
            + sparse_3d_wide_dst_len
            + dense_1d_wide_dst_len
            + dense_1d_narrow_dst_len;

        let mut dev_dst = 0u64;
        unsafe {
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut dev_dst, total_dst))
                .expect("alloc dst");
            driver
                .check("cuMemsetD8_v2", (driver.zero)(dev_dst, 0xaa, total_dst))
                .expect("zero dst");
        }

        let wide_base = dev_dst;
        let narrow_base = wide_base + wide_dst_len as u64;
        let sparse_2d_base = narrow_base + narrow_dst_len as u64;
        let sparse_3d_base = sparse_2d_base + sparse_2d_dst_len as u64;
        let sparse_3d_wide_base = sparse_3d_base + sparse_3d_dst_len as u64;
        let dense_1d_wide_base = sparse_3d_wide_base + sparse_3d_wide_dst_len as u64;
        let dense_1d_narrow_base = dense_1d_wide_base + dense_1d_wide_dst_len as u64;

        let dense_fields = vec![
            StridedChunkField {
                destination_base: wide_base,
                destination_stride: wide_dst_stride,
                source_offset: 0,
                nbytes: 512,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
            StridedChunkField {
                destination_base: narrow_base,
                destination_stride: narrow_rec_dst_stride,
                source_offset: 512,
                nbytes: 96,
                inner_count: 16,
                inner_source_stride: 96,
                inner_destination_stride: narrow_inner_dst_stride,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
        ];
        let sparse_2d_fields = vec![StridedChunkField {
            destination_base: sparse_2d_base,
            destination_stride: sparse_2d_dst_stride,
            source_offset: 64,
            nbytes: 96,
            inner_count: 1,
            inner_source_stride: 0,
            inner_destination_stride: 0,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        }];
        let sparse_3d_fields = vec![
            StridedChunkField {
                destination_base: sparse_3d_base,
                destination_stride: sparse_3d_rec_dst_stride,
                source_offset: 128,
                nbytes: 96,
                inner_count: 4,
                inner_source_stride: 128,
                inner_destination_stride: sparse_3d_inner_dst_stride,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
            StridedChunkField {
                destination_base: sparse_3d_wide_base,
                destination_stride: sparse_3d_wide_dst_stride,
                source_offset: 1024,
                nbytes: 512,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
        ];
        let dense_1d_fields = vec![
            StridedChunkField {
                destination_base: dense_1d_wide_base,
                destination_stride: dense_1d_wide_dst_len,
                source_offset: 0,
                nbytes: 512,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
            StridedChunkField {
                destination_base: dense_1d_narrow_base,
                destination_stride: dense_1d_narrow_dst_len,
                source_offset: 512,
                nbytes: 96,
                inner_count: 16,
                inner_source_stride: 96,
                inner_destination_stride: narrow_inner_dst_stride,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
        ];

        assert_eq!(
            chunk_device_bounce_bytes(
                dense_bytes,
                dense_rec_stride,
                dense_records,
                &dense_fields,
                false,
            ),
            (dense_bytes, true)
        );
        assert_eq!(
            chunk_device_bounce_bytes(
                sparse_2d_bytes,
                sparse_2d_rec_stride,
                sparse_2d_records,
                &sparse_2d_fields,
                false,
            ),
            (sparse_2d_rec_stride + 96, false)
        );
        assert_eq!(
            chunk_device_bounce_bytes(
                sparse_3d_bytes,
                sparse_3d_rec_stride,
                sparse_3d_records,
                &sparse_3d_fields,
                false,
            ),
            (3 * 128 + 96, false)
        );
        assert_eq!(
            chunk_device_bounce_bytes(dense_1d_bytes, dense_rec_stride, 1, &dense_1d_fields, false),
            (dense_1d_bytes, true)
        );

        let chunks = vec![
            Chunk {
                file: Arc::clone(&file),
                file_offset: 0,
                nbytes: dense_bytes,
                target: ChunkTarget::Strided {
                    record_stride: dense_rec_stride,
                    record_count: dense_records,
                    fields: dense_fields,
                },
            },
            Chunk {
                file: Arc::clone(&file),
                file_offset: sparse_2d_offset as u64,
                nbytes: sparse_2d_bytes,
                target: ChunkTarget::Strided {
                    record_stride: sparse_2d_rec_stride,
                    record_count: sparse_2d_records,
                    fields: sparse_2d_fields,
                },
            },
            Chunk {
                file: Arc::clone(&file),
                file_offset: sparse_3d_offset as u64,
                nbytes: sparse_3d_bytes,
                target: ChunkTarget::Strided {
                    record_stride: sparse_3d_rec_stride,
                    record_count: sparse_3d_records,
                    fields: sparse_3d_fields,
                },
            },
            Chunk {
                file: Arc::clone(&file),
                file_offset: dense_1d_offset as u64,
                nbytes: dense_1d_bytes,
                target: ChunkTarget::Strided {
                    record_stride: dense_rec_stride,
                    record_count: 1,
                    fields: dense_1d_fields,
                },
            },
        ];

        let plan = DeviceLoadPlan {
            chunks,
            plan: IoPlan {
                chunk_bytes: 32768,
                scratch_chunk_bytes: 32768,
                readers: 2,
                slots: 2,
                per_rank_budget: 131072,
            },
            scan_spans: Vec::new(),
            unified_memory: false,
        };

        unsafe { load_device_plan_direct(&driver, &path, &plan) }
            .expect("load_device_plan_direct");

        let mut host_out = vec![0u8; total_dst];
        unsafe {
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(host_out.as_mut_ptr().cast(), dev_dst, total_dst),
                )
                .expect("download dst");
            (driver.free)(dev_dst);
            (driver.primary_ctx_release)(device);
        }
        let _ = std::fs::remove_file(&path);

        // Verify dense wide field and untouched gaps.
        for rec in 0..dense_records {
            let src = rec * dense_rec_stride;
            let dst = rec * wide_dst_stride;
            assert_eq!(&host_out[dst..dst + 512], &payload[src..src + 512]);
            assert!(
                host_out[dst + 512..dst + wide_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
        // Verify dense narrow 3D field and untouched gaps.
        for rec in 0..dense_records {
            for inner in 0..16 {
                let src = rec * dense_rec_stride + 512 + inner * 96;
                let dst =
                    wide_dst_len + rec * narrow_rec_dst_stride + inner * narrow_inner_dst_stride;
                assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
                assert!(
                    host_out[dst + 96..dst + narrow_inner_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
        }
        // Verify sparse narrow 2D field and untouched gaps.
        let sparse_2d_out = wide_dst_len + narrow_dst_len;
        for rec in 0..sparse_2d_records {
            let src = sparse_2d_offset + rec * sparse_2d_rec_stride + 64;
            let dst = sparse_2d_out + rec * sparse_2d_dst_stride;
            assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
            assert!(
                host_out[dst + 96..dst + sparse_2d_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
        // Verify sparse narrow 3D field (with unaligned file offset skip = 64) and untouched gaps.
        let sparse_3d_out = sparse_2d_out + sparse_2d_dst_len;
        for rec in 0..sparse_3d_records {
            for inner in 0..4 {
                let src = sparse_3d_offset + rec * sparse_3d_rec_stride + 128 + inner * 128;
                let dst = sparse_3d_out
                    + rec * sparse_3d_rec_dst_stride
                    + inner * sparse_3d_inner_dst_stride;
                assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
                assert!(
                    host_out[dst + 96..dst + sparse_3d_inner_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
        }
        // Verify wide 2D direct-H2D sibling field inside the sparse 3D chunk.
        let sparse_3d_wide_out = sparse_3d_out + sparse_3d_dst_len;
        for rec in 0..sparse_3d_records {
            let src = sparse_3d_offset + rec * sparse_3d_rec_stride + 1024;
            let dst = sparse_3d_wide_out + rec * sparse_3d_wide_dst_stride;
            assert_eq!(&host_out[dst..dst + 512], &payload[src..src + 512]);
            assert!(
                host_out[dst + 512..dst + sparse_3d_wide_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
        // Verify dense 1-record 1D D2D (cuMemcpyAsync) and narrow 3D D2D fields.
        let dense_1d_wide_out = sparse_3d_wide_out + sparse_3d_wide_dst_len;
        assert_eq!(
            &host_out[dense_1d_wide_out..dense_1d_wide_out + 512],
            &payload[dense_1d_offset..dense_1d_offset + 512]
        );
        assert!(
            host_out[dense_1d_wide_out + 512..dense_1d_wide_out + dense_1d_wide_dst_len]
                .iter()
                .all(|&b| b == 0xaa)
        );
        let dense_1d_narrow_out = dense_1d_wide_out + dense_1d_wide_dst_len;
        for inner in 0..16 {
            let src = dense_1d_offset + 512 + inner * 96;
            let dst = dense_1d_narrow_out + inner * narrow_inner_dst_stride;
            assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
            assert!(
                host_out[dst + 96..dst + narrow_inner_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
    }

    #[test]
    fn live_cuda_unified_memory_narrow_bounce_gate_preserves_bytes() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let driver = Driver::load().expect("load CUDA driver");
        unsafe { driver.check("cuInit", (driver.init)(0)) }.expect("cuInit");
        let mut device = 0i32;
        unsafe { driver.check("cuDeviceGet", (driver.device)(&mut device, 0)) }
            .expect("cuDeviceGet");
        let mut ctx = null_mut();
        unsafe {
            driver.check(
                "cuDevicePrimaryCtxRetain",
                (driver.primary_ctx_retain)(&mut ctx, device),
            )
        }
        .expect("retain primary ctx");
        unsafe { driver.check("cuCtxSetCurrent", (driver.context_set)(ctx)) }
            .expect("set current ctx");

        // Exercise unified_memory = true end-to-end across:
        // 1. Mixed dense chunk (512 B wide + 128 B narrow 2D + 96x16 narrow 3D) -> whole-chunk
        //    bounce scatters every Device field (including 128 B and 512 B) from device memory.
        // 2. Dense 128 B-only chunk -> direct H2D.
        // 3. Dense 64 B-only chunk -> direct H2D.
        // 4. Sparse 96 B 2D chunk -> direct H2D (no sparse per-field bounce).
        // 5. Sparse 96 B 3D chunk at unaligned file offset (skip = 64) -> direct H2D.
        let mixed_rec_stride = 512 + 128 + 96 * 16; // 2176 bytes
        let mixed_records = 3usize;
        let mixed_bytes = mixed_rec_stride * mixed_records; // 6528 bytes

        let dense_128_offset = mixed_bytes.next_multiple_of(BLOCK);
        let dense_128_records = 16usize;
        let dense_128_bytes = 128 * dense_128_records; // 2048 bytes

        let dense_64_offset = (dense_128_offset + dense_128_bytes).next_multiple_of(BLOCK);
        let dense_64_records = 16usize;
        let dense_64_bytes = 64 * dense_64_records; // 1024 bytes

        let sparse_2d_offset = (dense_64_offset + dense_64_bytes).next_multiple_of(BLOCK);
        let sparse_2d_rec_stride = 4096usize;
        let sparse_2d_records = 2usize;
        let sparse_2d_bytes = sparse_2d_rec_stride * sparse_2d_records; // 8192 bytes

        let sparse_3d_offset = (sparse_2d_offset + sparse_2d_bytes).next_multiple_of(BLOCK) + 64;
        let sparse_3d_rec_stride = 8192usize;
        let sparse_3d_records = 2usize;
        let sparse_3d_bytes = sparse_3d_rec_stride * sparse_3d_records; // 16384 bytes

        let total_file_bytes = (sparse_3d_offset + sparse_3d_bytes).next_multiple_of(BLOCK);
        let payload: Vec<u8> = (0..total_file_bytes)
            .map(|i| ((i.wrapping_mul(149) ^ (i >> 4)) & 0xff) as u8)
            .collect();

        let path = std::env::temp_dir().join(format!(
            "flare-cuda-unified-bounce-{}.bin",
            std::process::id()
        ));
        std::fs::write(&path, &payload).unwrap();
        let file = Arc::new(File::open(&path).unwrap());

        let mixed_wide_dst_stride = 768usize;
        let mixed_wide_dst_len = mixed_records * mixed_wide_dst_stride;
        let mixed_128_dst_stride = 256usize;
        let mixed_128_dst_len = mixed_records * mixed_128_dst_stride;
        let mixed_96_inner_dst_stride = 288usize;
        let mixed_96_rec_dst_stride = 16 * mixed_96_inner_dst_stride;
        let mixed_96_dst_len = mixed_records * mixed_96_rec_dst_stride;
        let dense_128_dst_stride = 256usize;
        let dense_128_dst_len = dense_128_records * dense_128_dst_stride;
        let dense_64_dst_stride = 192usize;
        let dense_64_dst_len = dense_64_records * dense_64_dst_stride;
        let sparse_2d_dst_stride = 288usize;
        let sparse_2d_dst_len = sparse_2d_records * sparse_2d_dst_stride;
        let sparse_3d_inner_dst_stride = 256usize;
        let sparse_3d_rec_dst_stride = 4 * sparse_3d_inner_dst_stride;
        let sparse_3d_dst_len = sparse_3d_records * sparse_3d_rec_dst_stride;

        let total_dst = mixed_wide_dst_len
            + mixed_128_dst_len
            + mixed_96_dst_len
            + dense_128_dst_len
            + dense_64_dst_len
            + sparse_2d_dst_len
            + sparse_3d_dst_len;

        let mut dev_dst = 0u64;
        unsafe {
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut dev_dst, total_dst))
                .expect("alloc dst");
        }

        let mixed_wide_base = dev_dst;
        let mixed_128_base = mixed_wide_base + mixed_wide_dst_len as u64;
        let mixed_96_base = mixed_128_base + mixed_128_dst_len as u64;
        let dense_128_base = mixed_96_base + mixed_96_dst_len as u64;
        let dense_64_base = dense_128_base + dense_128_dst_len as u64;
        let sparse_2d_base = dense_64_base + dense_64_dst_len as u64;
        let sparse_3d_base = sparse_2d_base + sparse_2d_dst_len as u64;

        let mixed_fields = vec![
            StridedChunkField {
                destination_base: mixed_wide_base,
                destination_stride: mixed_wide_dst_stride,
                source_offset: 0,
                nbytes: 512,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
            StridedChunkField {
                destination_base: mixed_128_base,
                destination_stride: mixed_128_dst_stride,
                source_offset: 512,
                nbytes: 128,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
            StridedChunkField {
                destination_base: mixed_96_base,
                destination_stride: mixed_96_rec_dst_stride,
                source_offset: 640,
                nbytes: 96,
                inner_count: 16,
                inner_source_stride: 96,
                inner_destination_stride: mixed_96_inner_dst_stride,
                memory: Memory::Device,
                scan_span: None,
                alloc_offset_base: 0,
            },
        ];
        let dense_128_fields = vec![StridedChunkField {
            destination_base: dense_128_base,
            destination_stride: dense_128_dst_stride,
            source_offset: 0,
            nbytes: 128,
            inner_count: 1,
            inner_source_stride: 0,
            inner_destination_stride: 0,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        }];
        let dense_64_fields = vec![StridedChunkField {
            destination_base: dense_64_base,
            destination_stride: dense_64_dst_stride,
            source_offset: 0,
            nbytes: 64,
            inner_count: 1,
            inner_source_stride: 0,
            inner_destination_stride: 0,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        }];
        let sparse_2d_fields = vec![StridedChunkField {
            destination_base: sparse_2d_base,
            destination_stride: sparse_2d_dst_stride,
            source_offset: 64,
            nbytes: 96,
            inner_count: 1,
            inner_source_stride: 0,
            inner_destination_stride: 0,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        }];
        let sparse_3d_fields = vec![StridedChunkField {
            destination_base: sparse_3d_base,
            destination_stride: sparse_3d_rec_dst_stride,
            source_offset: 128,
            nbytes: 96,
            inner_count: 4,
            inner_source_stride: 128,
            inner_destination_stride: sparse_3d_inner_dst_stride,
            memory: Memory::Device,
            scan_span: None,
            alloc_offset_base: 0,
        }];

        assert_eq!(
            chunk_device_bounce_bytes(
                mixed_bytes,
                mixed_rec_stride,
                mixed_records,
                &mixed_fields,
                true,
            ),
            (mixed_bytes, true)
        );
        assert_eq!(
            chunk_device_bounce_bytes(
                dense_128_bytes,
                128,
                dense_128_records,
                &dense_128_fields,
                true,
            ),
            (0, false)
        );
        assert_eq!(
            chunk_device_bounce_bytes(dense_64_bytes, 64, dense_64_records, &dense_64_fields, true),
            (0, false)
        );
        assert_eq!(
            chunk_device_bounce_bytes(
                sparse_2d_bytes,
                sparse_2d_rec_stride,
                sparse_2d_records,
                &sparse_2d_fields,
                true,
            ),
            (0, false)
        );
        assert_eq!(
            chunk_device_bounce_bytes(
                sparse_3d_bytes,
                sparse_3d_rec_stride,
                sparse_3d_records,
                &sparse_3d_fields,
                true,
            ),
            (0, false)
        );

        let make_direct_chunks = || {
            vec![
                Chunk {
                    file: Arc::clone(&file),
                    file_offset: dense_128_offset as u64,
                    nbytes: dense_128_bytes,
                    target: ChunkTarget::Strided {
                        record_stride: 128,
                        record_count: dense_128_records,
                        fields: dense_128_fields.clone(),
                    },
                },
                Chunk {
                    file: Arc::clone(&file),
                    file_offset: dense_64_offset as u64,
                    nbytes: dense_64_bytes,
                    target: ChunkTarget::Strided {
                        record_stride: 64,
                        record_count: dense_64_records,
                        fields: dense_64_fields.clone(),
                    },
                },
                Chunk {
                    file: Arc::clone(&file),
                    file_offset: sparse_2d_offset as u64,
                    nbytes: sparse_2d_bytes,
                    target: ChunkTarget::Strided {
                        record_stride: sparse_2d_rec_stride,
                        record_count: sparse_2d_records,
                        fields: sparse_2d_fields.clone(),
                    },
                },
                Chunk {
                    file: Arc::clone(&file),
                    file_offset: sparse_3d_offset as u64,
                    nbytes: sparse_3d_bytes,
                    target: ChunkTarget::Strided {
                        record_stride: sparse_3d_rec_stride,
                        record_count: sparse_3d_records,
                        fields: sparse_3d_fields.clone(),
                    },
                },
            ]
        };
        let direct_chunks = make_direct_chunks();
        assert_eq!(required_device_bounce_bytes(&direct_chunks, true), 0);

        let mut all_chunks = vec![Chunk {
            file: Arc::clone(&file),
            file_offset: 0,
            nbytes: mixed_bytes,
            target: ChunkTarget::Strided {
                record_stride: mixed_rec_stride,
                record_count: mixed_records,
                fields: mixed_fields,
            },
        }];
        all_chunks.extend(make_direct_chunks());
        assert_eq!(required_device_bounce_bytes(&all_chunks, true), mixed_bytes);

        let io_plan = IoPlan {
            chunk_bytes: 32768,
            scratch_chunk_bytes: 32768,
            readers: 2,
            slots: 2,
            per_rank_budget: 131072,
        };

        let verify_direct_regions = |host_out: &[u8]| {
            let dense_128_out = mixed_wide_dst_len + mixed_128_dst_len + mixed_96_dst_len;
            for rec in 0..dense_128_records {
                let src = dense_128_offset + rec * 128;
                let dst = dense_128_out + rec * dense_128_dst_stride;
                assert_eq!(&host_out[dst..dst + 128], &payload[src..src + 128]);
                assert!(
                    host_out[dst + 128..dst + dense_128_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
            let dense_64_out = dense_128_out + dense_128_dst_len;
            for rec in 0..dense_64_records {
                let src = dense_64_offset + rec * 64;
                let dst = dense_64_out + rec * dense_64_dst_stride;
                assert_eq!(&host_out[dst..dst + 64], &payload[src..src + 64]);
                assert!(
                    host_out[dst + 64..dst + dense_64_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
            let sparse_2d_out = dense_64_out + dense_64_dst_len;
            for rec in 0..sparse_2d_records {
                let src = sparse_2d_offset + rec * sparse_2d_rec_stride + 64;
                let dst = sparse_2d_out + rec * sparse_2d_dst_stride;
                assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
                assert!(
                    host_out[dst + 96..dst + sparse_2d_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
            let sparse_3d_out = sparse_2d_out + sparse_2d_dst_len;
            for rec in 0..sparse_3d_records {
                for inner in 0..4 {
                    let src = sparse_3d_offset + rec * sparse_3d_rec_stride + 128 + inner * 128;
                    let dst = sparse_3d_out
                        + rec * sparse_3d_rec_dst_stride
                        + inner * sparse_3d_inner_dst_stride;
                    assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
                    assert!(
                        host_out[dst + 96..dst + sparse_3d_inner_dst_stride]
                            .iter()
                            .all(|&b| b == 0xaa)
                    );
                }
            }
        };

        // Pass 1: zero-bounce unified-memory plan (no eligible chunks -> bounce buffer omitted).
        let zero_bounce_plan = DeviceLoadPlan {
            chunks: direct_chunks,
            plan: io_plan,
            scan_spans: Vec::new(),
            unified_memory: true,
        };
        let mut host_out = vec![0u8; total_dst];
        unsafe {
            driver
                .check("cuMemsetD8_v2", (driver.zero)(dev_dst, 0xaa, total_dst))
                .expect("zero dst");
            load_device_plan_direct(&driver, &path, &zero_bounce_plan)
                .expect("zero-bounce unified load");
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(host_out.as_mut_ptr().cast(), dev_dst, total_dst),
                )
                .expect("download dst");
        }
        verify_direct_regions(&host_out);

        // Pass 2: mixed unified-memory plan (whole-chunk bounce for mixed dense 96+128+512 B
        // chunk, direct H2D for 128 B, 64 B, sparse 2D, and sparse 3D chunks).
        let mixed_plan = DeviceLoadPlan {
            chunks: all_chunks,
            plan: io_plan,
            scan_spans: Vec::new(),
            unified_memory: true,
        };
        unsafe {
            driver
                .check("cuMemsetD8_v2", (driver.zero)(dev_dst, 0xaa, total_dst))
                .expect("zero dst");
            load_device_plan_direct(&driver, &path, &mixed_plan).expect("mixed unified load");
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(host_out.as_mut_ptr().cast(), dev_dst, total_dst),
                )
                .expect("download dst");
            (driver.free)(dev_dst);
            (driver.primary_ctx_release)(device);
        }
        let _ = std::fs::remove_file(&path);

        for rec in 0..mixed_records {
            let src = rec * mixed_rec_stride;
            let dst = rec * mixed_wide_dst_stride;
            assert_eq!(&host_out[dst..dst + 512], &payload[src..src + 512]);
            assert!(
                host_out[dst + 512..dst + mixed_wide_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
        for rec in 0..mixed_records {
            let src = rec * mixed_rec_stride + 512;
            let dst = mixed_wide_dst_len + rec * mixed_128_dst_stride;
            assert_eq!(&host_out[dst..dst + 128], &payload[src..src + 128]);
            assert!(
                host_out[dst + 128..dst + mixed_128_dst_stride]
                    .iter()
                    .all(|&b| b == 0xaa)
            );
        }
        let mixed_96_out = mixed_wide_dst_len + mixed_128_dst_len;
        for rec in 0..mixed_records {
            for inner in 0..16 {
                let src = rec * mixed_rec_stride + 640 + inner * 96;
                let dst = mixed_96_out
                    + rec * mixed_96_rec_dst_stride
                    + inner * mixed_96_inner_dst_stride;
                assert_eq!(&host_out[dst..dst + 96], &payload[src..src + 96]);
                assert!(
                    host_out[dst + 96..dst + mixed_96_inner_dst_stride]
                        .iter()
                        .all(|&b| b == 0xaa)
                );
            }
        }
        verify_direct_regions(&host_out);
    }
}
