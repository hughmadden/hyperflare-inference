/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Wire framing, secret authentication, and schema validation for two-stage pipeline serving.
//!
//! This module is intentionally decoupled from `RankExecutor` and local execution queues so
//! synchronous lock-step serving and future asynchronous cohort pipelining can share the same
//! authenticated channel, schema handshake, and bulk tensor transfer format.

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{ErrorKind, IoSlice, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, Shutdown as NetShutdown, SocketAddr, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use blake2::digest::consts::U32;
use blake2::{Blake2b, Digest};

use crate::cache::PageId;
use crate::execution::{
    BufferDescriptor, BufferReadback, Dtype, ExecutionManifest, GraphDescriptor, GraphKind,
    OutputReadback, SamplingMode, Upload,
};
use crate::{Error, ExecutionError, Failure, Result};

/// Output buffer prefix declared on upstream stage A for each generation graph.
pub const PIPELINE_OUT_PREFIX: &str = "pipeline_out_";
/// Input buffer prefix declared on downstream stage B for each generation graph.
pub const PIPELINE_IN_PREFIX: &str = "pipeline_in_";
/// Decode-only int64 `[max_active]` input carrying per-slot pending tokens on upstream stage A.
pub const PIPELINE_PENDING_BUFFER: &str = "pipeline_pending";

// One upstream prompt runs at a time. Its D2H copy completes before the
// next graph starts. Preserve the graph-specific matrix on the wire.
pub(super) const PREFILL_ROWS: &str = "pipeline_out_prefill_rows";

pub(in crate::execution) fn resolve_output<'a>(
    manifest: &'a ExecutionManifest,
    graph: &GraphDescriptor,
    binding: &OutputReadback,
) -> Result<Cow<'a, BufferDescriptor>> {
    let buffer = manifest.buffer(&binding.buffer_name)?;
    // A legacy graph named prefill_rows already owns a rank-two matrix
    // with this name. Only the rank-three allocation needs a row view.
    if buffer.name != PREFILL_ROWS
        || (buffer.shape.len() == 2
            && buffer.name.strip_prefix(PIPELINE_OUT_PREFIX) == Some(graph.name.as_str()))
    {
        return Ok(Cow::Borrowed(buffer));
    }
    let invalid = || {
        Error::execution(
            ExecutionError::Manifest,
            format!("invalid shared prefill output on graph {:?}", graph.name),
        )
    };
    let [1, rows, width] = buffer.shape.as_slice() else {
        return Err(invalid());
    };
    let elements = rows.checked_mul(*width).ok_or_else(invalid)?;
    if !matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
        || graph.batch_capacity != 1
        || !binding.rank_zero_only
        || graph.token_capacity == 0
        || graph.token_capacity > *rows
        || *width == 0
        || buffer.dtype != Dtype::Bfloat16
        || buffer.strides != [elements, *width, 1]
        || elements.checked_mul(buffer.dtype.size()) != Some(buffer.nbytes)
    {
        return Err(invalid());
    }
    // Both products are bounded by the checked physical extent above.
    let cols = graph.token_capacity * width;
    Ok(Cow::Owned(BufferDescriptor {
        name: format!("{PIPELINE_OUT_PREFIX}{}", graph.name),
        address: buffer.address,
        nbytes: cols * buffer.dtype.size(),
        dtype: buffer.dtype,
        shape: vec![1, cols],
        strides: vec![cols, 1],
    }))
}

const MAGIC: [u8; 8] = *b"FLRPIPE1";
// Version 5 binds authenticated setup challenges/MACs, RDMA confirmation, and step headers.
pub(super) const PROTOCOL_VERSION: u32 = 5;
pub const MAX_STAGE_RAILS: usize = 4;

pub(super) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const STEP_TIMEOUT: Duration = Duration::from_secs(120);
pub(super) const MIGRATE_TIMEOUT: Duration = Duration::from_secs(120);
pub(super) const DRAIN_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const ACCEPT_POLL_INTERVAL_PROTOCOL: Duration = Duration::from_millis(50);
const READ_IDLE_POLL_TIMEOUT: Duration = Duration::from_millis(250);

const COALESCE_THRESHOLD_BYTES: usize = 256 * 1024;
const MAX_HANDSHAKE_SUMMARY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HANDSHAKE_FRAME_BYTES: usize = MAX_HANDSHAKE_SUMMARY_BYTES + 256;
const MAX_STEP_HEADER_BYTES: usize = 1024 * 1024;
const MAX_MIGRATE_HEADER_BYTES: usize = 8 * 1024 * 1024 + 64;
const MAX_ERROR_MESSAGE_BYTES: usize = 4096;
const MAX_NAME_BYTES: usize = 512;
const MAX_IDENTITY_BYTES: usize = 256;
const MAX_SHAPE_DIMS: usize = 8;
const MAX_GRAPHS: usize = 1024;
const MAX_BINDINGS_PER_GRAPH: usize = 1024;
const MAX_SNAPSHOT_RANGES: usize = 1_048_576;
pub(super) const MAX_UPLOADS_PER_STEP: usize = 4096;
pub(super) const MAX_STEP_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;
pub const MAX_BOUNDARY_BYTES: usize = 512 * 1024 * 1024;
pub(super) const MAX_MIGRATE_PAIRS: usize = 1_048_576;

pub const DEFAULT_STAGE_RDMA_MIN_BYTES: usize = 128 * 1024;
pub const DEFAULT_STAGE_P2P_MIN_BYTES: usize = 4 * 1024 * 1024;

/// Negotiation mode for RoCEv2 boundary RDMA transport.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum StageRdmaMode {
    #[default]
    Auto,
    On,
    Off,
}

/// Explicit RoCEv2 transport configuration (replaces ambient `FLARE_STAGE_RDMA*` env switches).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StageRdmaConfig {
    pub mode: StageRdmaMode,
    pub devs: Vec<String>,
    pub min_bytes: usize,
    pub traffic_class: Option<u8>,
}

impl Default for StageRdmaConfig {
    fn default() -> Self {
        Self {
            mode: StageRdmaMode::Auto,
            devs: Vec::new(),
            min_bytes: DEFAULT_STAGE_RDMA_MIN_BYTES,
            traffic_class: None,
        }
    }
}

/// Explicit Stage B single-H2D + CUDA P2P broadcast configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StageP2pConfig {
    pub enabled: bool,
    pub min_bytes: usize,
}

impl Default for StageP2pConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_bytes: DEFAULT_STAGE_P2P_MIN_BYTES,
        }
    }
}

pub(super) const TAG_HELLO_CLIENT: u8 = 1;
pub(super) const TAG_HELLO_SERVER: u8 = 2;
pub(super) const TAG_HELLO_CONFIRM: u8 = 3;
pub(super) const TAG_STEP_REQ: u8 = 4;
pub(super) const TAG_STEP_OK: u8 = 5;
pub(super) const TAG_MIGRATE_KV_REQ: u8 = 6;
pub(super) const TAG_MIGRATE_KV_OK: u8 = 7;
pub(super) const TAG_DRAIN_REQ: u8 = 8;
pub(super) const TAG_DRAIN_OK: u8 = 9;
pub(super) const TAG_ERROR: u8 = 10;
pub(super) const TAG_PREFIX_REQ: u8 = 11;
pub(super) const TAG_PREFIX_OK: u8 = 12;
pub(super) const TAG_DATA_SETUP_REQ: u8 = 13;
pub(super) const TAG_DATA_SETUP_OK: u8 = 14;
pub(super) const TAG_DATA_SETUP_CONFIRM: u8 = 15;

const BOUNDARY_MODE_NONE: u8 = 0;
const BOUNDARY_MODE_TCP_SINGLE: u8 = 1;
const BOUNDARY_MODE_TCP_STRIPED: u8 = 2;
#[cfg(feature = "roce")]
const BOUNDARY_MODE_RDMA: u8 = 3;

pub(super) fn stage_err(message: impl Into<String>) -> Error {
    Error::execution(ExecutionError::Worker, message)
}

pub(super) fn io_err(error: std::io::Error) -> Error {
    ExecutionError::Worker(Failure::caused_by("pipeline stage socket failed", error)).into()
}

/// Role of one side of a two-stage pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StageRole {
    /// Front-half rank group executing layers before the boundary readback.
    Upstream,
    /// Back-half rank group owning the authoritative scheduler and sampling.
    Downstream,
}

impl StageRole {
    fn to_u8(self) -> u8 {
        match self {
            Self::Upstream => 1,
            Self::Downstream => 2,
        }
    }

    fn from_u8(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Upstream),
            2 => Ok(Self::Downstream),
            _ => Err(stage_err(format!("invalid pipeline stage role {value}"))),
        }
    }
}

/// Core-level metadata supplied alongside `ExecutionManifest` for cross-stage validation.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StageMetadata {
    /// Core cryptographic identity digest when available from runtime server configuration.
    pub identity: Option<String>,
    /// Prepared sequence limit when available from runtime server configuration.
    pub max_sequence_tokens: Option<u64>,
    /// Count of KV cache pages resident in device VRAM when host-backed VMM pages are configured.
    pub device_pages: Option<u32>,
    /// True when `device_pages: None` authoritatively indicates every KV page resides in VRAM.
    pub device_pages_authoritative: bool,
}

/// 256-bit shared authentication secret loaded from a `0600` hex key file.
///
/// Secret bytes are redacted from `Debug` output and cleared on drop.
#[derive(Clone)]
pub struct StageSecret([u8; 32]);

impl StageSecret {
    /// Construct a secret directly from 32 decoded key bytes.
    pub fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Parse a 64-character ASCII hexadecimal secret with an optional trailing newline.
    pub fn parse_hex(raw: &[u8]) -> Result<Self> {
        let trimmed = raw
            .strip_suffix(b"\r\n")
            .or_else(|| raw.strip_suffix(b"\n"))
            .unwrap_or(raw);
        if trimmed.len() != 64 {
            return Err(Error::execution(
                ExecutionError::State,
                "stage key file must contain exactly 64 ASCII hexadecimal characters with an optional trailing newline",
            ));
        }
        let mut decoded = [0u8; 32];
        for (slot, pair) in decoded.iter_mut().zip(trimmed.chunks_exact(2)) {
            let hi = decode_hex_nibble(pair[0]).ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "stage key file contains non-hexadecimal characters",
                )
            })?;
            let lo = decode_hex_nibble(pair[1]).ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "stage key file contains non-hexadecimal characters",
                )
            })?;
            *slot = (hi << 4) | lo;
        }
        Ok(Self(decoded))
    }

    /// Load and validate a stage key file, requiring mode `0600` on Unix.
    pub fn load_file(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|error| {
            ExecutionError::State(Failure::caused_by(
                format!("cannot open stage key file {}", path.display()),
                error,
            ))
        })?;
        let metadata = file.metadata().map_err(|error| {
            ExecutionError::State(Failure::caused_by(
                format!("cannot stat stage key file {}", path.display()),
                error,
            ))
        })?;
        if !metadata.is_file() {
            return Err(Error::execution(
                ExecutionError::State,
                format!("stage key path {} must be a regular file", path.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = metadata.permissions().mode() & 0o777;
            if mode != 0o600 {
                return Err(Error::execution(
                    ExecutionError::State,
                    format!(
                        "stage key file {} must have permissions 0600 (found {:04o})",
                        path.display(),
                        mode
                    ),
                ));
            }
        }
        let mut raw = Vec::with_capacity(66);
        file.take(129).read_to_end(&mut raw).map_err(|error| {
            ExecutionError::State(Failure::caused_by(
                format!("cannot read stage key file {}", path.display()),
                error,
            ))
        })?;
        let result = if raw.len() > 128 {
            Err(Error::execution(
                ExecutionError::State,
                "stage key file exceeds maximum key length",
            ))
        } else {
            Self::parse_hex(&raw)
        };
        zeroize_bytes(&mut raw);
        result
    }

    /// Bind both ends to the same ordered pair of signed model identities.
    pub fn for_pair(&self, upstream: &str, downstream: &str) -> Result<Self> {
        for identity in [upstream, downstream] {
            if identity.len() != 64 || !identity.as_bytes().iter().all(u8::is_ascii_hexdigit) {
                return Err(stage_err(
                    "stage identities must be 64 hexadecimal characters",
                ));
            }
        }
        let upstream = upstream.to_ascii_lowercase();
        let downstream = downstream.to_ascii_lowercase();
        if upstream == downstream {
            return Err(stage_err(
                "upstream and downstream stage identities must differ",
            ));
        }
        Ok(Self(self.mac(
            b"flare-pipeline-v1-pair",
            &[upstream.as_bytes(), downstream.as_bytes()],
        )))
    }

    pub(super) fn mac(&self, domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
        hmac_blake2b_256(&self.0, domain, parts)
    }
}

impl std::fmt::Debug for StageSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StageSecret(<redacted>)")
    }
}

impl Drop for StageSecret {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

fn zeroize_bytes(bytes: &mut [u8]) {
    for byte in bytes {
        // SAFETY: `byte` is a valid, aligned mutable reference for the lifetime of this call.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    std::sync::atomic::compiler_fence(Ordering::SeqCst);
}

fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub(super) fn hmac_blake2b_256_bytes(key: &[u8; 32], domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    hmac_blake2b_256(key, domain, parts)
}

fn hmac_blake2b_256(key: &[u8; 32], domain: &[u8], parts: &[&[u8]]) -> [u8; 32] {
    const BLOCK: usize = 128;
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..key.len() {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Blake2b::<U32>::new();
    inner.update(ipad);
    inner.update((domain.len() as u32).to_le_bytes());
    inner.update(domain);
    for part in parts {
        inner.update((part.len() as u64).to_le_bytes());
        inner.update(part);
    }
    let inner_digest: [u8; 32] = inner.finalize().into();

    let mut outer = Blake2b::<U32>::new();
    outer.update(opad);
    outer.update(inner_digest);
    let result: [u8; 32] = outer.finalize().into();

    zeroize_bytes(&mut ipad);
    zeroize_bytes(&mut opad);
    result
}

pub(super) fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    // SAFETY: Reading a stack local through volatile prevents compiler short-circuiting.
    unsafe { std::ptr::read_volatile(&diff) == 0 }
}

pub(super) fn generate_nonce() -> Result<[u8; 32]> {
    #[cfg(unix)]
    {
        let mut nonce = [0u8; 32];
        let mut urandom = std::fs::File::open("/dev/urandom").map_err(|error| {
            ExecutionError::State(Failure::caused_by("cannot open /dev/urandom", error))
        })?;
        urandom.read_exact(&mut nonce).map_err(|error| {
            ExecutionError::State(Failure::caused_by("cannot read random nonce", error))
        })?;
        Ok(nonce)
    }
    #[cfg(not(unix))]
    {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::sync::atomic::AtomicU64;
        use std::time::{SystemTime, UNIX_EPOCH};

        static COUNTER: AtomicU64 = AtomicU64::new(1);
        let mut hash = Blake2b::<U32>::new();
        hash.update(b"flare-stage-nonce-fallback-v1");
        hash.update(std::process::id().to_le_bytes());
        hash.update(COUNTER.fetch_add(1, Ordering::Relaxed).to_le_bytes());
        if let Ok(elapsed) = SystemTime::now().duration_since(UNIX_EPOCH) {
            hash.update(elapsed.as_nanos().to_le_bytes());
        }
        for i in 0u64..8 {
            let state = RandomState::new();
            let mut hasher = state.build_hasher();
            hasher.write_u64(i);
            hash.update(hasher.finish().to_le_bytes());
        }
        Ok(hash.finalize().into())
    }
}

/// True when an IPv4 address is loopback, RFC 1918 private, or IPv4 link-local (never wildcard/public).
fn is_allowed_ipv4(ip: Ipv4Addr) -> bool {
    if ip.is_unspecified() || ip.is_broadcast() || ip.is_multicast() || ip.is_documentation() {
        return false;
    }
    ip.is_loopback() || ip.is_private() || ip.is_link_local()
}

/// True when an IPv6 address is loopback, ULA (`fc00::/7`), link-local (`fe80::/10`), or an
/// IPv4-mapped address whose embedded IPv4 address is itself allowed.
fn is_allowed_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_unspecified() || ip.is_multicast() {
        return false;
    }
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_allowed_ipv4(mapped);
    }
    let first = ip.segments()[0];
    let is_ula = (first & 0xfe00) == 0xfc00;
    let is_link_local = (first & 0xffc0) == 0xfe80;
    ip.is_loopback() || is_ula || is_link_local
}

/// True when an IP address is permitted for stage-to-stage transport (loopback or private/link-local).
pub fn is_allowed_stage_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_allowed_ipv4(v4),
        IpAddr::V6(v6) => is_allowed_ipv6(v6),
    }
}

/// Parse a `HOST:PORT` stage endpoint restricted to loopback or explicit private IP addresses.
///
/// Wildcard binds (`0.0.0.0`, `::`), public addresses, and external DNS lookups are rejected.
/// Literal `localhost:<port>` maps to `127.0.0.1:<port>`.
pub fn parse_stage_addr(raw: &str, allow_ephemeral_port: bool) -> Result<SocketAddr> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::execution(
            ExecutionError::State,
            "pipeline stage address must not be empty",
        ));
    }
    let addr = if let Ok(parsed) = trimmed.parse::<SocketAddr>() {
        parsed
    } else if let Some(port_str) = trimmed.strip_prefix("localhost:") {
        let port = port_str.parse::<u16>().map_err(|_| {
            Error::execution(
                ExecutionError::State,
                format!("invalid port in stage address {trimmed:?}"),
            )
        })?;
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port)
    } else {
        return Err(Error::execution(
            ExecutionError::State,
            format!(
                "stage address {trimmed:?} must be an explicit loopback or private IP HOST:PORT literal"
            ),
        ));
    };
    if !allow_ephemeral_port && addr.port() == 0 {
        return Err(Error::execution(
            ExecutionError::State,
            format!("stage address {addr} requires a nonzero port"),
        ));
    }
    if !is_allowed_stage_ip(addr.ip()) {
        return Err(Error::execution(
            ExecutionError::State,
            format!("stage address {addr} is outside allowed loopback and private address ranges"),
        ));
    }
    Ok(addr)
}

/// Parse one or more comma-separated `HOST:PORT` stage rail addresses.
pub fn parse_stage_addrs(raw: &str, allow_ephemeral_port: bool) -> Result<Vec<SocketAddr>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(Error::execution(
            ExecutionError::State,
            "pipeline stage address list must not be empty",
        ));
    }
    let mut out = Vec::new();
    for item in trimmed.split(',') {
        let addr = parse_stage_addr(item, allow_ephemeral_port)?;
        if out.contains(&addr) {
            return Err(Error::execution(
                ExecutionError::State,
                format!("duplicate pipeline stage rail address {addr}"),
            ));
        }
        out.push(addr);
        if out.len() > MAX_STAGE_RAILS {
            return Err(Error::execution(
                ExecutionError::State,
                format!("at most {MAX_STAGE_RAILS} pipeline stage rails are supported"),
            ));
        }
    }
    Ok(out)
}

/// True when `name` uses any reserved two-stage pipeline buffer naming convention.
pub fn is_pipeline_buffer_name(name: &str) -> bool {
    name == PIPELINE_PENDING_BUFFER
        || name.starts_with(PIPELINE_OUT_PREFIX)
        || name.starts_with(PIPELINE_IN_PREFIX)
}

/// True when a manifest declares any pipeline boundary or pending-token buffer or binding.
pub fn has_pipeline_bindings(manifest: &ExecutionManifest) -> bool {
    manifest
        .buffers
        .iter()
        .any(|buffer| is_pipeline_buffer_name(&buffer.name))
        || manifest.graphs.iter().any(|graph| {
            graph
                .input_bindings
                .iter()
                .any(|binding| is_pipeline_buffer_name(&binding.buffer_name))
                || graph
                    .output_bindings
                    .iter()
                    .any(|binding| is_pipeline_buffer_name(&binding.buffer_name))
        })
}

/// True when a graph transfers hidden-state activations across the A->B pipeline boundary.
pub fn is_boundary_graph_kind(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Decode | GraphKind::Prefill | GraphKind::TerminalPrefill
    )
}

/// True when a graph kind is supported in plain-generation two-stage serving.
pub fn is_supported_pipeline_graph_kind(kind: GraphKind) -> bool {
    matches!(
        kind,
        GraphKind::Init
            | GraphKind::Restore
            | GraphKind::Snapshot
            | GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::Decode
            | GraphKind::Resume
            | GraphKind::Vision
    )
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct BufferSpec {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub nbytes: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct GraphSummary {
    pub name: String,
    pub kind: GraphKind,
    pub sampling_mode: SamplingMode,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    /// Shared non-pipeline input bindings sorted by buffer name.
    pub shared_inputs: Vec<BufferSpec>,
    /// Stage-specific boundary buffer (`pipeline_out_<name>` on A, `pipeline_in_<name>` on B)
    /// for `Decode`, `Prefill`, and `TerminalPrefill` graphs.
    pub boundary: Option<BufferSpec>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct CacheSummary {
    pub page_tokens: u64,
    pub page_capacity: u64,
    pub row_capacity: u64,
    pub snapshot_pages: Vec<(u32, u32)>,
    /// Resolved VRAM tier start (`0..effective_device_pages` in device VRAM; remainder in host RAM).
    pub effective_device_pages: Option<u64>,
}

/// Canonical schema and capacity descriptor exchanged during the stage handshake.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct StageSummary {
    pub role: StageRole,
    pub abi_version: u32,
    pub identity: Option<String>,
    pub max_sequence_tokens: Option<u64>,
    pub max_active: usize,
    pub completion_token_capacity: usize,
    pub offload: bool,
    pub cache: Option<CacheSummary>,
    pub graphs: Vec<GraphSummary>,
}

impl StageSummary {
    /// Validate one stage's manifest against the two-stage pipeline contract and build its summary.
    pub(super) fn from_manifest(
        manifest: &ExecutionManifest,
        role: StageRole,
        metadata: &StageMetadata,
    ) -> Result<Self> {
        manifest.validate()?;
        if manifest.offload.is_some() && (!cfg!(feature = "server") || manifest.cache.is_none()) {
            return Err(stage_err(
                "paired prefix tiers require a server with KV cache geometry",
            ));
        }
        if manifest.graphs.is_empty() || manifest.graphs.len() > MAX_GRAPHS {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!(
                    "pipeline manifest graph count {} is outside 1..={MAX_GRAPHS}",
                    manifest.graphs.len()
                ),
            ));
        }
        if let Some(identity) = &metadata.identity
            && (identity.is_empty() || identity.len() > MAX_IDENTITY_BYTES)
        {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "stage identity length is invalid",
            ));
        }

        let cache = match &manifest.cache {
            Some(cache) => {
                if cache.page_tokens == 0 || cache.page_capacity == 0 {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "pipeline cache geometry requires positive page_tokens and page_capacity",
                    ));
                }
                if cache.snapshot_pages.len() > MAX_SNAPSHOT_RANGES {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "pipeline cache snapshot_pages exceeds protocol limit",
                    ));
                }
                let effective_device_pages =
                    match (metadata.device_pages, metadata.device_pages_authoritative) {
                        (Some(dp), _) => {
                            let dp = u64::from(dp);
                            if dp == 0 || dp > cache.page_capacity {
                                return Err(Error::execution(
                                    ExecutionError::Manifest,
                                    format!(
                                        "device_pages {dp} is outside 1..={}",
                                        cache.page_capacity
                                    ),
                                ));
                            }
                            Some(dp)
                        }
                        (None, true) => Some(cache.page_capacity),
                        (None, false) => None,
                    };
                Some(CacheSummary {
                    page_tokens: cache.page_tokens,
                    page_capacity: cache.page_capacity,
                    row_capacity: cache.row_capacity,
                    snapshot_pages: cache
                        .snapshot_pages
                        .iter()
                        .map(|range| (range.start, range.end))
                        .collect(),
                    effective_device_pages,
                })
            }
            None => {
                if metadata.device_pages.is_some() {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        "device_pages specified without KV cache geometry",
                    ));
                }
                None
            }
        };

        // Fail closed if any stray buffer uses the opposite stage's naming convention.
        for buffer in &manifest.buffers {
            match role {
                StageRole::Upstream => {
                    if buffer.name.starts_with(PIPELINE_IN_PREFIX) {
                        return Err(Error::execution(
                            ExecutionError::Manifest,
                            format!(
                                "upstream stage manifest contains downstream buffer {:?}",
                                buffer.name
                            ),
                        ));
                    }
                }
                StageRole::Downstream => {
                    if buffer.name.starts_with(PIPELINE_OUT_PREFIX)
                        || buffer.name == PIPELINE_PENDING_BUFFER
                    {
                        return Err(Error::execution(
                            ExecutionError::Manifest,
                            format!(
                                "downstream stage manifest contains upstream buffer {:?}",
                                buffer.name
                            ),
                        ));
                    }
                }
            }
        }

        let mut has_generation_graph = false;
        let mut graphs = Vec::with_capacity(manifest.graphs.len());
        let expected_pending_bytes = manifest
            .max_active
            .checked_mul(Dtype::Int64.size())
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    "pipeline_pending byte count overflow",
                )
            })?;

        for graph in &manifest.graphs {
            if !is_supported_pipeline_graph_kind(graph.kind) {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "paired pipeline serving does not support graph {:?} of kind {:?}; speculative, mixed, scored prefill, and diffusion graphs are rejected",
                        graph.name, graph.kind
                    ),
                ));
            }
            if graph.name.len() > MAX_NAME_BYTES {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!("graph name {:?} exceeds protocol limit", graph.name),
                ));
            }
            if graph.input_bindings.len() > MAX_BINDINGS_PER_GRAPH {
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "graph {:?} input binding count {} exceeds protocol limit",
                        graph.name,
                        graph.input_bindings.len()
                    ),
                ));
            }

            let is_boundary = is_boundary_graph_kind(graph.kind);
            has_generation_graph |= is_boundary;

            let expected_out = format!("{PIPELINE_OUT_PREFIX}{}", graph.name);
            let expected_in = format!("{PIPELINE_IN_PREFIX}{}", graph.name);

            let mut saw_pending = false;
            let mut boundary_in: Option<BufferSpec> = None;
            let mut shared_inputs = Vec::with_capacity(graph.input_bindings.len());

            for binding in &graph.input_bindings {
                let buffer = manifest.buffer(&binding.buffer_name)?;
                if buffer.name.len() > MAX_NAME_BYTES || buffer.shape.len() > MAX_SHAPE_DIMS {
                    return Err(Error::execution(
                        ExecutionError::Manifest,
                        format!(
                            "input buffer {:?} in graph {:?} exceeds protocol metadata limits",
                            buffer.name, graph.name
                        ),
                    ));
                }
                match role {
                    StageRole::Upstream => {
                        if buffer.name == PIPELINE_PENDING_BUFFER {
                            if graph.kind != GraphKind::Decode {
                                return Err(Error::execution(
                                    ExecutionError::Manifest,
                                    format!(
                                        "upstream graph {:?} of kind {:?} must not bind {PIPELINE_PENDING_BUFFER}",
                                        graph.name, graph.kind
                                    ),
                                ));
                            }
                            if buffer.dtype != Dtype::Int64
                                || buffer.shape != [manifest.max_active]
                                || buffer.nbytes != expected_pending_bytes
                            {
                                return Err(Error::execution(
                                    ExecutionError::Manifest,
                                    format!(
                                        "{PIPELINE_PENDING_BUFFER} in graph {:?} must be Int64[{}] ({expected_pending_bytes} bytes); got {:?}{:?} ({} bytes)",
                                        graph.name,
                                        manifest.max_active,
                                        buffer.dtype,
                                        buffer.shape,
                                        buffer.nbytes
                                    ),
                                ));
                            }
                            saw_pending = true;
                            continue;
                        }
                        if buffer.name.starts_with(PIPELINE_IN_PREFIX)
                            || buffer.name.starts_with(PIPELINE_OUT_PREFIX)
                        {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "upstream graph {:?} has unexpected pipeline input binding {:?}",
                                    graph.name, buffer.name
                                ),
                            ));
                        }
                    }
                    StageRole::Downstream => {
                        if buffer.name == PIPELINE_PENDING_BUFFER
                            || buffer.name.starts_with(PIPELINE_OUT_PREFIX)
                        {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "downstream graph {:?} has unexpected upstream input binding {:?}",
                                    graph.name, buffer.name
                                ),
                            ));
                        }
                        if buffer.name.starts_with(PIPELINE_IN_PREFIX) {
                            if !is_boundary || buffer.name != expected_in {
                                return Err(Error::execution(
                                    ExecutionError::Manifest,
                                    format!(
                                        "downstream graph {:?} bound unexpected pipeline input {:?}",
                                        graph.name, buffer.name
                                    ),
                                ));
                            }
                            validate_boundary_buffer(graph, &buffer.name, buffer)?;
                            boundary_in = Some(BufferSpec {
                                name: buffer.name.clone(),
                                dtype: buffer.dtype,
                                shape: buffer.shape.clone(),
                                nbytes: buffer.nbytes,
                            });
                            continue;
                        }
                    }
                }
                shared_inputs.push(BufferSpec {
                    name: buffer.name.clone(),
                    dtype: buffer.dtype,
                    shape: buffer.shape.clone(),
                    nbytes: buffer.nbytes,
                });
            }

            shared_inputs.sort_by(|a, b| a.name.cmp(&b.name));

            let boundary = match role {
                StageRole::Upstream => {
                    if graph.kind == GraphKind::Decode && !saw_pending {
                        return Err(Error::execution(
                            ExecutionError::Manifest,
                            format!(
                                "upstream Decode graph {:?} must bind {PIPELINE_PENDING_BUFFER} Int64[{}]",
                                graph.name, manifest.max_active
                            ),
                        ));
                    }
                    if is_boundary {
                        if graph.output_bindings.len() != 1 {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "upstream generation graph {:?} must declare exactly one output_binding ({expected_out:?}); found {}",
                                    graph.name,
                                    graph.output_bindings.len()
                                ),
                            ));
                        }
                        let out = &graph.output_bindings[0];
                        let buffer = resolve_output(manifest, graph, out)?;
                        if buffer.name != expected_out {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "upstream generation graph {:?} must output {expected_out:?}; found {:?}",
                                    graph.name, out.buffer_name
                                ),
                            ));
                        }
                        if !out.rank_zero_only {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "upstream output binding {expected_out:?} on graph {:?} requires rank_zero_only = true",
                                    graph.name
                                ),
                            ));
                        }
                        validate_boundary_buffer(graph, &buffer.name, &buffer)?;
                        Some(BufferSpec {
                            name: buffer.name.clone(),
                            dtype: buffer.dtype,
                            shape: buffer.shape.clone(),
                            nbytes: buffer.nbytes,
                        })
                    } else {
                        if !graph.output_bindings.is_empty() {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "upstream non-generation graph {:?} of kind {:?} must not declare output_bindings",
                                    graph.name, graph.kind
                                ),
                            ));
                        }
                        None
                    }
                }
                StageRole::Downstream => {
                    if !graph.output_bindings.is_empty() {
                        return Err(Error::execution(
                            ExecutionError::Manifest,
                            format!(
                                "downstream graph {:?} must not declare output_bindings",
                                graph.name
                            ),
                        ));
                    }
                    if is_boundary {
                        let Some(spec) = boundary_in else {
                            return Err(Error::execution(
                                ExecutionError::Manifest,
                                format!(
                                    "downstream generation graph {:?} is missing required input binding {expected_in:?}",
                                    graph.name
                                ),
                            ));
                        };
                        Some(spec)
                    } else {
                        None
                    }
                }
            };

            graphs.push(GraphSummary {
                name: graph.name.clone(),
                kind: graph.kind,
                sampling_mode: graph.sampling_mode,
                batch_capacity: graph.batch_capacity,
                token_capacity: graph.token_capacity,
                packed_token_capacity: graph.packed_token_capacity,
                prefill_capacity: graph.prefill_capacity,
                shared_inputs,
                boundary,
            });
        }

        if !has_generation_graph {
            return Err(Error::execution(
                ExecutionError::Manifest,
                "paired pipeline manifest must contain at least one Decode, Prefill, or TerminalPrefill graph",
            ));
        }

        Ok(Self {
            role,
            abi_version: manifest.abi_version,
            identity: metadata.identity.clone(),
            max_sequence_tokens: metadata.max_sequence_tokens,
            max_active: manifest.max_active,
            completion_token_capacity: manifest.completion_token_capacity,
            offload: manifest.offload.is_some(),
            cache,
            graphs,
        })
    }

    /// Verify that an upstream stage A summary and downstream stage B summary are strictly compatible.
    pub(super) fn verify_pair(upstream: &Self, downstream: &Self) -> Result<()> {
        if upstream.role != StageRole::Upstream || downstream.role != StageRole::Downstream {
            return Err(stage_err(format!(
                "invalid stage role pairing: upstream={:?}, downstream={:?}",
                upstream.role, downstream.role
            )));
        }
        if upstream.abi_version != downstream.abi_version {
            return Err(stage_err(format!(
                "stage ABI version mismatch: upstream {} vs downstream {}",
                upstream.abi_version, downstream.abi_version
            )));
        }
        if upstream.max_active != downstream.max_active {
            return Err(stage_err(format!(
                "stage max_active mismatch: upstream {} vs downstream {}",
                upstream.max_active, downstream.max_active
            )));
        }
        if upstream.completion_token_capacity != downstream.completion_token_capacity {
            return Err(stage_err(format!(
                "stage completion_token_capacity mismatch: upstream {} vs downstream {}",
                upstream.completion_token_capacity, downstream.completion_token_capacity
            )));
        }
        if let (Some(up_seq), Some(down_seq)) =
            (upstream.max_sequence_tokens, downstream.max_sequence_tokens)
            && up_seq != down_seq
        {
            return Err(stage_err(format!(
                "stage max_sequence_tokens mismatch: upstream {up_seq} vs downstream {down_seq}"
            )));
        }
        if upstream.offload != downstream.offload {
            return Err(stage_err("both stages must enable prefix offload together"));
        }
        match (&upstream.cache, &downstream.cache) {
            (None, None) => {}
            (Some(up), Some(down)) => {
                if up.page_tokens != down.page_tokens {
                    return Err(stage_err(format!(
                        "stage KV cache page_tokens mismatch: upstream {} vs downstream {}",
                        up.page_tokens, down.page_tokens
                    )));
                }
                if up.page_capacity != down.page_capacity {
                    return Err(stage_err(format!(
                        "stage KV cache page_capacity mismatch: upstream {} vs downstream {}",
                        up.page_capacity, down.page_capacity
                    )));
                }
                if up.row_capacity != down.row_capacity {
                    return Err(stage_err(format!(
                        "stage KV cache row_capacity mismatch: upstream {} vs downstream {}",
                        up.row_capacity, down.row_capacity
                    )));
                }
                if up.snapshot_pages != down.snapshot_pages {
                    return Err(stage_err(
                        "stage KV cache snapshot_pages layout differs between upstream and downstream",
                    ));
                }
                if up.effective_device_pages != down.effective_device_pages {
                    return Err(stage_err(format!(
                        "stage KV cache device_pages tier start mismatch: upstream {:?} vs downstream {:?}",
                        up.effective_device_pages, down.effective_device_pages
                    )));
                }
            }
            _ => {
                return Err(stage_err(
                    "stage KV cache presence differs between upstream and downstream",
                ));
            }
        }
        if upstream.graphs.len() != downstream.graphs.len() {
            return Err(stage_err(format!(
                "stage graph count mismatch: upstream {} vs downstream {}",
                upstream.graphs.len(),
                downstream.graphs.len()
            )));
        }
        for (index, (up, down)) in upstream.graphs.iter().zip(&downstream.graphs).enumerate() {
            if up.name != down.name
                || up.kind != down.kind
                || up.sampling_mode != down.sampling_mode
                || up.batch_capacity != down.batch_capacity
                || up.token_capacity != down.token_capacity
                || up.packed_token_capacity != down.packed_token_capacity
                || up.prefill_capacity != down.prefill_capacity
            {
                return Err(stage_err(format!(
                    "stage graph {index} metadata mismatch: upstream ({:?}, {:?}, B={}, W={}, P={}) vs downstream ({:?}, {:?}, B={}, W={}, P={})",
                    up.name,
                    up.kind,
                    up.batch_capacity,
                    up.token_capacity,
                    up.packed_token_capacity,
                    down.name,
                    down.kind,
                    down.batch_capacity,
                    down.token_capacity,
                    down.packed_token_capacity,
                )));
            }
            if up.shared_inputs != down.shared_inputs {
                return Err(stage_err(format!(
                    "stage graph {:?} shared input bindings differ between upstream and downstream",
                    up.name
                )));
            }
            match (&up.boundary, &down.boundary) {
                (None, None) => {}
                (Some(up_b), Some(down_b)) => {
                    let expected_out = format!("{PIPELINE_OUT_PREFIX}{}", up.name);
                    let expected_in = format!("{PIPELINE_IN_PREFIX}{}", down.name);
                    if up_b.name != expected_out || down_b.name != expected_in {
                        return Err(stage_err(format!(
                            "stage graph {:?} boundary names invalid: upstream {:?}, downstream {:?}",
                            up.name, up_b.name, down_b.name
                        )));
                    }
                    if up_b.dtype != down_b.dtype
                        || up_b.shape != down_b.shape
                        || up_b.nbytes != down_b.nbytes
                    {
                        return Err(stage_err(format!(
                            "stage graph {:?} boundary layout mismatch: upstream {:?}{:?} ({} bytes) vs downstream {:?}{:?} ({} bytes)",
                            up.name,
                            up_b.dtype,
                            up_b.shape,
                            up_b.nbytes,
                            down_b.dtype,
                            down_b.shape,
                            down_b.nbytes
                        )));
                    }
                }
                _ => {
                    return Err(stage_err(format!(
                        "stage graph {:?} boundary presence differs between upstream and downstream",
                        up.name
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn encode(&self) -> Result<Vec<u8>> {
        let mut buf = Vec::with_capacity(4096);
        buf.push(self.role.to_u8());
        write_u32(&mut buf, self.abi_version);
        match &self.identity {
            Some(id) => {
                buf.push(1);
                write_str(&mut buf, id)?;
            }
            None => buf.push(0),
        }
        match self.max_sequence_tokens {
            Some(tokens) => {
                buf.push(1);
                write_u64(&mut buf, tokens);
            }
            None => buf.push(0),
        }
        write_u64(&mut buf, self.max_active as u64);
        write_u64(&mut buf, self.completion_token_capacity as u64);
        buf.push(u8::from(self.offload));
        match &self.cache {
            Some(cache) => {
                buf.push(1);
                write_u64(&mut buf, cache.page_tokens);
                write_u64(&mut buf, cache.page_capacity);
                write_u64(&mut buf, cache.row_capacity);
                write_u32(
                    &mut buf,
                    u32::try_from(cache.snapshot_pages.len())
                        .map_err(|_| stage_err("snapshot_pages count exceeds u32"))?,
                );
                for &(start, end) in &cache.snapshot_pages {
                    write_u32(&mut buf, start);
                    write_u32(&mut buf, end);
                }
                match cache.effective_device_pages {
                    Some(dp) => {
                        buf.push(1);
                        write_u64(&mut buf, dp);
                    }
                    None => buf.push(0),
                }
            }
            None => buf.push(0),
        }
        write_u32(
            &mut buf,
            u32::try_from(self.graphs.len()).map_err(|_| stage_err("graph count exceeds u32"))?,
        );
        for graph in &self.graphs {
            write_str(&mut buf, &graph.name)?;
            buf.push(encode_graph_kind(graph.kind)?);
            buf.push(encode_sampling_mode(graph.sampling_mode));
            write_u64(&mut buf, graph.batch_capacity as u64);
            write_u64(&mut buf, graph.token_capacity as u64);
            write_u64(&mut buf, graph.packed_token_capacity as u64);
            write_u64(&mut buf, graph.prefill_capacity as u64);
            write_u32(
                &mut buf,
                u32::try_from(graph.shared_inputs.len())
                    .map_err(|_| stage_err("shared input count exceeds u32"))?,
            );
            for input in &graph.shared_inputs {
                encode_buffer_spec(&mut buf, input)?;
            }
            match &graph.boundary {
                Some(boundary) => {
                    buf.push(1);
                    encode_buffer_spec(&mut buf, boundary)?;
                }
                None => buf.push(0),
            }
        }
        if buf.len() > MAX_HANDSHAKE_SUMMARY_BYTES {
            return Err(stage_err("encoded stage summary exceeds protocol limit"));
        }
        Ok(buf)
    }

    pub(super) fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = SliceReader::new(bytes);
        let role = StageRole::from_u8(reader.read_u8()?)?;
        let abi_version = reader.read_u32()?;
        let identity = match reader.read_u8()? {
            0 => None,
            1 => Some(reader.read_str(MAX_IDENTITY_BYTES)?),
            _ => return Err(stage_err("invalid stage summary identity flag")),
        };
        let max_sequence_tokens = match reader.read_u8()? {
            0 => None,
            1 => Some(reader.read_u64()?),
            _ => return Err(stage_err("invalid stage summary max_sequence_tokens flag")),
        };
        let max_active = reader.read_usize()?;
        let completion_token_capacity = reader.read_usize()?;
        let offload = match reader.read_u8()? {
            0 => false,
            1 => true,
            _ => return Err(stage_err("invalid prefix offload flag")),
        };
        let cache = match reader.read_u8()? {
            0 => None,
            1 => {
                let page_tokens = reader.read_u64()?;
                let page_capacity = reader.read_u64()?;
                let row_capacity = reader.read_u64()?;
                let snapshot_count = reader.read_u32()? as usize;
                if snapshot_count > MAX_SNAPSHOT_RANGES {
                    return Err(stage_err(
                        "stage summary snapshot_pages count exceeds limit",
                    ));
                }
                let mut snapshot_pages = Vec::with_capacity(snapshot_count);
                for _ in 0..snapshot_count {
                    let start = reader.read_u32()?;
                    let end = reader.read_u32()?;
                    snapshot_pages.push((start, end));
                }
                let effective_device_pages = match reader.read_u8()? {
                    0 => None,
                    1 => Some(reader.read_u64()?),
                    _ => return Err(stage_err("invalid stage summary device_pages flag")),
                };
                Some(CacheSummary {
                    page_tokens,
                    page_capacity,
                    row_capacity,
                    snapshot_pages,
                    effective_device_pages,
                })
            }
            _ => return Err(stage_err("invalid stage summary cache flag")),
        };
        let graph_count = reader.read_u32()? as usize;
        if graph_count == 0 || graph_count > MAX_GRAPHS {
            return Err(stage_err("stage summary graph count out of range"));
        }
        let mut graphs = Vec::with_capacity(graph_count);
        for _ in 0..graph_count {
            let name = reader.read_str(MAX_NAME_BYTES)?;
            let kind = decode_graph_kind(reader.read_u8()?)?;
            let sampling_mode = decode_sampling_mode(reader.read_u8()?)?;
            let batch_capacity = reader.read_usize()?;
            let token_capacity = reader.read_usize()?;
            let packed_token_capacity = reader.read_usize()?;
            let prefill_capacity = reader.read_usize()?;
            let input_count = reader.read_u32()? as usize;
            if input_count > MAX_BINDINGS_PER_GRAPH {
                return Err(stage_err("stage summary input binding count exceeds limit"));
            }
            let mut shared_inputs = Vec::with_capacity(input_count);
            for _ in 0..input_count {
                shared_inputs.push(decode_buffer_spec(&mut reader)?);
            }
            let boundary = match reader.read_u8()? {
                0 => None,
                1 => Some(decode_buffer_spec(&mut reader)?),
                _ => return Err(stage_err("invalid stage summary boundary flag")),
            };
            graphs.push(GraphSummary {
                name,
                kind,
                sampling_mode,
                batch_capacity,
                token_capacity,
                packed_token_capacity,
                prefill_capacity,
                shared_inputs,
                boundary,
            });
        }
        reader.finish()?;
        Ok(Self {
            role,
            abi_version,
            identity,
            max_sequence_tokens,
            max_active,
            completion_token_capacity,
            offload,
            cache,
            graphs,
        })
    }
}

fn validate_boundary_buffer(
    graph: &GraphDescriptor,
    name: &str,
    buffer: &crate::execution::BufferDescriptor,
) -> Result<()> {
    if buffer.dtype != Dtype::Bfloat16 {
        return Err(Error::execution(
            ExecutionError::Manifest,
            format!(
                "pipeline boundary buffer {name:?} on graph {:?} must have dtype Bfloat16; got {:?}",
                graph.name, buffer.dtype
            ),
        ));
    }
    if buffer.shape.len() != 2 || buffer.shape[0] != graph.batch_capacity || buffer.shape[1] == 0 {
        return Err(Error::execution(
            ExecutionError::Manifest,
            format!(
                "pipeline boundary buffer {name:?} on graph {:?} must have 2D shape [{}, >0]; got {:?}",
                graph.name, graph.batch_capacity, buffer.shape
            ),
        ));
    }
    let expected_nbytes = buffer.shape[0]
        .checked_mul(buffer.shape[1])
        .and_then(|elements| elements.checked_mul(Dtype::Bfloat16.size()))
        .ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                format!("pipeline boundary buffer {name:?} byte size overflow"),
            )
        })?;
    if buffer.nbytes != expected_nbytes || buffer.nbytes > MAX_BOUNDARY_BYTES {
        return Err(Error::execution(
            ExecutionError::Manifest,
            format!(
                "pipeline boundary buffer {name:?} on graph {:?} has byte size {} (expected {expected_nbytes}, max {MAX_BOUNDARY_BYTES})",
                graph.name, buffer.nbytes
            ),
        ));
    }
    Ok(())
}

fn encode_dtype(dtype: Dtype) -> u8 {
    match dtype {
        Dtype::Bool => 0,
        Dtype::Uint8 => 1,
        Dtype::Float8E4m3fn => 2,
        Dtype::Int32 => 3,
        Dtype::Int64 => 4,
        Dtype::Float32 => 5,
        Dtype::Float16 => 6,
        Dtype::Bfloat16 => 7,
    }
}

fn decode_dtype(value: u8) -> Result<Dtype> {
    match value {
        0 => Ok(Dtype::Bool),
        1 => Ok(Dtype::Uint8),
        2 => Ok(Dtype::Float8E4m3fn),
        3 => Ok(Dtype::Int32),
        4 => Ok(Dtype::Int64),
        5 => Ok(Dtype::Float32),
        6 => Ok(Dtype::Float16),
        7 => Ok(Dtype::Bfloat16),
        _ => Err(stage_err(format!("invalid pipeline dtype tag {value}"))),
    }
}

fn encode_graph_kind(kind: GraphKind) -> Result<u8> {
    match kind {
        GraphKind::Init => Ok(0),
        GraphKind::Restore => Ok(1),
        GraphKind::Snapshot => Ok(2),
        GraphKind::Prefill => Ok(3),
        GraphKind::TerminalPrefill => Ok(4),
        GraphKind::Decode => Ok(5),
        GraphKind::Resume => Ok(6),
        GraphKind::Vision => Ok(7),
        _ => Err(stage_err(format!(
            "unsupported pipeline graph kind {kind:?}"
        ))),
    }
}

fn decode_graph_kind(value: u8) -> Result<GraphKind> {
    match value {
        0 => Ok(GraphKind::Init),
        1 => Ok(GraphKind::Restore),
        2 => Ok(GraphKind::Snapshot),
        3 => Ok(GraphKind::Prefill),
        4 => Ok(GraphKind::TerminalPrefill),
        5 => Ok(GraphKind::Decode),
        6 => Ok(GraphKind::Resume),
        7 => Ok(GraphKind::Vision),
        _ => Err(stage_err(format!(
            "invalid pipeline graph kind tag {value}"
        ))),
    }
}

fn encode_sampling_mode(mode: SamplingMode) -> u8 {
    match mode {
        SamplingMode::General => 0,
    }
}

fn decode_sampling_mode(value: u8) -> Result<SamplingMode> {
    match value {
        0 => Ok(SamplingMode::General),
        _ => Err(stage_err(format!(
            "invalid pipeline sampling mode tag {value}"
        ))),
    }
}

fn encode_buffer_spec(buf: &mut Vec<u8>, spec: &BufferSpec) -> Result<()> {
    write_str(buf, &spec.name)?;
    buf.push(encode_dtype(spec.dtype));
    write_u32(
        buf,
        u32::try_from(spec.shape.len()).map_err(|_| stage_err("buffer rank exceeds u32"))?,
    );
    for &dim in &spec.shape {
        write_u64(buf, dim as u64);
    }
    write_u64(buf, spec.nbytes as u64);
    Ok(())
}

fn decode_buffer_spec(reader: &mut SliceReader<'_>) -> Result<BufferSpec> {
    let name = reader.read_str(MAX_NAME_BYTES)?;
    let dtype = decode_dtype(reader.read_u8()?)?;
    let ndim = reader.read_u32()? as usize;
    if ndim == 0 || ndim > MAX_SHAPE_DIMS {
        return Err(stage_err("buffer shape rank out of range"));
    }
    let mut shape = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        shape.push(reader.read_usize()?);
    }
    let nbytes = reader.read_usize()?;
    Ok(BufferSpec {
        name,
        dtype,
        shape,
        nbytes,
    })
}

pub(super) fn write_u32(buf: &mut Vec<u8>, value: u32) {
    buf.extend_from_slice(&value.to_le_bytes());
}

pub(super) fn write_u64(buf: &mut Vec<u8>, value: u64) {
    buf.extend_from_slice(&value.to_le_bytes());
}

fn write_str(buf: &mut Vec<u8>, value: &str) -> Result<()> {
    let len = u32::try_from(value.len()).map_err(|_| stage_err("wire string exceeds u32"))?;
    write_u32(buf, len);
    buf.extend_from_slice(value.as_bytes());
    Ok(())
}

pub(super) struct SliceReader<'a> {
    bytes: &'a [u8],
}

impl<'a> SliceReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub(super) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        if len > self.bytes.len() {
            return Err(stage_err("truncated pipeline protocol message"));
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    pub(super) fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    pub(super) fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    pub(super) fn read_usize(&mut self) -> Result<usize> {
        usize::try_from(self.read_u64()?)
            .map_err(|_| stage_err("pipeline protocol integer exceeds usize"))
    }

    pub(super) fn read_array_32(&mut self) -> Result<[u8; 32]> {
        Ok(self.read_bytes(32)?.try_into().unwrap())
    }

    pub(super) fn read_str(&mut self, max_len: usize) -> Result<String> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(stage_err(format!(
                "pipeline protocol string length {len} exceeds limit {max_len}"
            )));
        }
        let raw = self.read_bytes(len)?;
        let text = std::str::from_utf8(raw)
            .map_err(|_| stage_err("pipeline protocol string is not valid UTF-8"))?;
        Ok(text.to_owned())
    }

    pub(super) fn finish(self) -> Result<()> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err(stage_err("trailing bytes in pipeline protocol message"))
        }
    }
}

/// Decoded upload span referencing contiguous received payload storage.
#[derive(Clone, Debug)]
pub(super) struct ReceivedUploadSpan {
    pub buffer: String,
    pub offset: usize,
    pub start: usize,
    pub end: usize,
}

/// Decoded upstream step request with payload stored in the channel's reusable receive buffer.
#[derive(Clone, Debug)]
pub(super) struct StepRequestHeader {
    pub seq: u64,
    pub graph_index: usize,
    pub spans: Vec<ReceivedUploadSpan>,
    pub total_payload_bytes: usize,
    pub dst_slot: Option<u8>,
}

/// Framed TCP transport for two-stage pipeline messages.
///
#[derive(Clone, Copy, Debug)]
pub(super) struct BoundaryPayload<'a> {
    pub buffer_name: &'a str,
    pub dtype: Dtype,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub slab_ptr: Option<usize>,
    #[cfg_attr(not(feature = "roce"), allow(dead_code))]
    pub host_offset: usize,
}

impl<'a> From<&'a BufferReadback> for BoundaryPayload<'a> {
    fn from(readback: &'a BufferReadback) -> Self {
        Self {
            buffer_name: &readback.buffer_name,
            dtype: readback.dtype,
            shape: &readback.shape,
            bytes: &readback.bytes,
            slab_ptr: None,
            host_offset: 0,
        }
    }
}

impl<'a, 'b: 'a> From<&'a crate::execution::transport::BorrowedOutputReadback<'b>>
    for BoundaryPayload<'a>
{
    fn from(readback: &'a crate::execution::transport::BorrowedOutputReadback<'b>) -> Self {
        Self {
            buffer_name: readback.buffer_name,
            dtype: readback.dtype,
            shape: readback.shape,
            bytes: readback.bytes,
            slab_ptr: readback.slab_ptr,
            host_offset: readback.host_offset,
        }
    }
}

/// Small messages coalesce into a single `write_all` call. Large upload and boundary frames write
/// headers and payload slices together via `write_vectored` to avoid both small TCP packets and
/// extra multi-megabyte tensor copies.
pub(super) struct StageChannel {
    stream: TcpStream,
    tx_buf: Vec<u8>,
    session_key: Option<[u8; 32]>,
    striped_tcp: Option<super::transport::StripedTcpTransport>,
    #[cfg(feature = "roce")]
    rdma_tx: Option<super::rdma::StageRdmaTx>,
    #[cfg(feature = "roce")]
    rdma_rx: Option<super::rdma::StageRdmaRx>,
    #[cfg(feature = "roce")]
    rdma_drain_error: Option<String>,
}

impl StageChannel {
    pub(super) fn new(stream: TcpStream) -> Result<Self> {
        super::transport::configure_data_socket(&stream)?;
        stream
            .set_read_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        stream
            .set_write_timeout(Some(HANDSHAKE_TIMEOUT))
            .map_err(io_err)?;
        Ok(Self {
            stream,
            tx_buf: Vec::with_capacity(COALESCE_THRESHOLD_BYTES),
            session_key: None,
            striped_tcp: None,
            #[cfg(feature = "roce")]
            rdma_tx: None,
            #[cfg(feature = "roce")]
            rdma_rx: None,
            #[cfg(feature = "roce")]
            rdma_drain_error: None,
        })
    }

    pub(super) fn session_key(&self) -> Result<&[u8; 32]> {
        self.session_key
            .as_ref()
            .ok_or_else(|| stage_err("stage session key missing before handshake"))
    }

    pub(super) fn set_striped_tcp(&mut self, striped: super::transport::StripedTcpTransport) {
        self.striped_tcp = Some(striped);
    }

    #[cfg(feature = "roce")]
    pub(super) fn set_rdma_tx(&mut self, rdma: super::rdma::StageRdmaTx) {
        self.rdma_tx = Some(rdma);
    }

    #[cfg(feature = "roce")]
    pub(super) fn set_rdma_rx(&mut self, rdma: super::rdma::StageRdmaRx) {
        self.rdma_rx = Some(rdma);
    }

    #[cfg(feature = "roce")]
    pub(super) fn has_rdma_tx(&self) -> bool {
        self.rdma_tx.is_some()
    }

    #[cfg(feature = "roce")]
    pub(super) fn record_rdma_drain_error(&mut self, reason: impl Into<String>) {
        if self.rdma_drain_error.is_none() {
            self.rdma_drain_error = Some(reason.into());
        }
    }

    /// Tear down `rdma_tx` cleanly when TCP fallback is confirmed, recording any failure on this
    /// channel so session close never reports `drained = true` after an unconfirmed teardown (R04).
    #[cfg(feature = "roce")]
    pub(super) fn drain_and_clear_rdma_tx(&mut self) -> Result<()> {
        if let Some(reason) = &self.rdma_drain_error {
            return Err(stage_err(reason.clone()));
        }
        let res = self
            .rdma_tx
            .as_mut()
            .map_or(Ok(()), super::rdma::StageRdmaTx::drain_teardown);
        match res {
            Ok(()) => {
                self.rdma_tx = None;
                Ok(())
            }
            Err(err) => {
                self.rdma_drain_error = Some(err.to_string());
                Err(err)
            }
        }
    }

    #[cfg(feature = "roce")]
    pub(super) fn has_rdma_rx(&self) -> bool {
        self.rdma_rx.is_some()
    }

    #[cfg(test)]
    pub(super) fn tcp_rail_transfer_counts(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        self.striped_tcp
            .as_ref()
            .map(super::transport::StripedTcpTransport::transfer_byte_counts)
    }

    /// Explicitly tear down RDMA QPs and MRs in dependency order so failures report `drained = false`.
    pub(super) fn drain_rdma(&mut self) -> Result<()> {
        #[cfg(feature = "roce")]
        {
            if let Some(reason) = &self.rdma_drain_error {
                return Err(stage_err(reason.clone()));
            }
            let rx_res = self
                .rdma_rx
                .as_mut()
                .map_or(Ok(()), super::rdma::StageRdmaRx::drain_teardown);
            let tx_res = self
                .rdma_tx
                .as_mut()
                .map_or(Ok(()), super::rdma::StageRdmaTx::drain_teardown);
            if let Err(err) = rx_res.and(tx_res) {
                self.rdma_drain_error = Some(err.to_string());
                return Err(err);
            }
        }
        Ok(())
    }

    pub(super) fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.stream
    }

    pub(super) fn shutdown(&self) {
        let _ = self.stream.shutdown(NetShutdown::Both);
    }

    fn set_timeouts(&self, timeout: Duration) -> Result<()> {
        self.stream
            .set_read_timeout(Some(timeout))
            .map_err(io_err)?;
        self.stream
            .set_write_timeout(Some(timeout))
            .map_err(io_err)?;
        Ok(())
    }

    /// Run downstream (client) side of the mutual challenge-response and schema handshake.
    pub(super) fn handshake_downstream(
        &mut self,
        secret: &StageSecret,
        downstream_summary: &StageSummary,
    ) -> Result<StageSummary> {
        let client_nonce = generate_nonce()?;
        self.handshake_downstream_with_nonce(secret, downstream_summary, client_nonce)
    }

    pub(super) fn handshake_downstream_with_nonce(
        &mut self,
        secret: &StageSecret,
        downstream_summary: &StageSummary,
        client_nonce: [u8; 32],
    ) -> Result<StageSummary> {
        self.set_timeouts(HANDSHAKE_TIMEOUT)?;
        let version_bytes = PROTOCOL_VERSION.to_le_bytes();
        let down_bytes = downstream_summary.encode()?;
        let client_mac = secret.mac(
            b"flare-stage-client-hello-v1",
            &[&version_bytes, &client_nonce, &down_bytes],
        );

        let mut body = Vec::with_capacity(8 + 4 + 32 + 4 + down_bytes.len() + 32);
        body.extend_from_slice(&MAGIC);
        write_u32(&mut body, PROTOCOL_VERSION);
        body.extend_from_slice(&client_nonce);
        write_u32(&mut body, down_bytes.len() as u32);
        body.extend_from_slice(&down_bytes);
        body.extend_from_slice(&client_mac);
        self.send_control(TAG_HELLO_CLIENT, &body)?;

        let (tag, server_body) = self.recv_control(HANDSHAKE_TIMEOUT)?;
        if tag == TAG_ERROR {
            return Err(stage_err(format!(
                "upstream stage rejected handshake: {}",
                decode_error_body(&server_body)
            )));
        }
        if tag != TAG_HELLO_SERVER {
            return Err(stage_err(format!(
                "expected upstream handshake reply {TAG_HELLO_SERVER}, received {tag}"
            )));
        }
        let mut reader = SliceReader::new(&server_body);
        if reader.read_bytes(MAGIC.len())? != MAGIC {
            return Err(stage_err("invalid upstream pipeline protocol magic"));
        }
        let version = reader.read_u32()?;
        if version != PROTOCOL_VERSION {
            return Err(stage_err(format!(
                "unsupported upstream pipeline protocol version {version}"
            )));
        }
        let server_nonce = reader.read_array_32()?;
        if constant_time_eq(&server_nonce, &client_nonce) {
            return Err(stage_err("upstream stage echoed client handshake nonce"));
        }
        let up_len = reader.read_u32()? as usize;
        if up_len > MAX_HANDSHAKE_SUMMARY_BYTES {
            return Err(stage_err("upstream stage summary exceeds protocol limit"));
        }
        let up_bytes = reader.read_bytes(up_len)?;
        let server_mac = reader.read_array_32()?;
        reader.finish()?;

        let expected_server_mac = secret.mac(
            b"flare-stage-server-hello-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                up_bytes,
                &down_bytes,
            ],
        );
        if !constant_time_eq(&server_mac, &expected_server_mac) {
            return Err(stage_err("upstream stage handshake authentication failed"));
        }

        let upstream_summary = StageSummary::decode(up_bytes)?;
        StageSummary::verify_pair(&upstream_summary, downstream_summary)?;

        let confirm_mac = secret.mac(
            b"flare-stage-client-confirm-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                up_bytes,
                &down_bytes,
            ],
        );
        self.send_control(TAG_HELLO_CONFIRM, &confirm_mac)?;
        self.session_key = Some(secret.mac(
            b"flare-stage-session-key-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                up_bytes,
                &down_bytes,
            ],
        ));
        self.set_timeouts(STEP_TIMEOUT)?;
        Ok(upstream_summary)
    }

    /// Run upstream (server) side of the mutual challenge-response and schema handshake.
    pub(super) fn handshake_upstream(
        &mut self,
        secret: &StageSecret,
        upstream_summary: &StageSummary,
    ) -> Result<StageSummary> {
        let server_nonce = generate_nonce()?;
        self.handshake_upstream_with_nonce(secret, upstream_summary, server_nonce)
    }

    pub(super) fn handshake_upstream_with_nonce(
        &mut self,
        secret: &StageSecret,
        upstream_summary: &StageSummary,
        mut server_nonce: [u8; 32],
    ) -> Result<StageSummary> {
        self.set_timeouts(HANDSHAKE_TIMEOUT)?;
        let version_bytes = PROTOCOL_VERSION.to_le_bytes();
        let (tag, client_body) = self.recv_control(HANDSHAKE_TIMEOUT)?;
        if tag != TAG_HELLO_CLIENT {
            let err = stage_err(format!(
                "expected downstream handshake {TAG_HELLO_CLIENT}, received {tag}"
            ));
            let _ = self.send_error(&err.to_string());
            return Err(err);
        }
        let mut reader = SliceReader::new(&client_body);
        if reader.read_bytes(MAGIC.len())? != MAGIC {
            let err = stage_err("invalid downstream pipeline protocol magic");
            let _ = self.send_error(&err.to_string());
            return Err(err);
        }
        let version = reader.read_u32()?;
        if version != PROTOCOL_VERSION {
            let err = stage_err(format!(
                "unsupported downstream pipeline protocol version {version}"
            ));
            let _ = self.send_error(&err.to_string());
            return Err(err);
        }
        let client_nonce = reader.read_array_32()?;
        let down_len = reader.read_u32()? as usize;
        if down_len > MAX_HANDSHAKE_SUMMARY_BYTES {
            let err = stage_err("downstream stage summary exceeds protocol limit");
            let _ = self.send_error(&err.to_string());
            return Err(err);
        }
        let down_bytes = reader.read_bytes(down_len)?;
        let client_mac = reader.read_array_32()?;
        reader.finish()?;

        let expected_client_mac = secret.mac(
            b"flare-stage-client-hello-v1",
            &[&version_bytes, &client_nonce, down_bytes],
        );
        if !constant_time_eq(&client_mac, &expected_client_mac) {
            let err = stage_err("downstream stage handshake authentication failed");
            let _ = self.send_error("stage handshake authentication failed");
            return Err(err);
        }

        let downstream_summary = match StageSummary::decode(down_bytes) {
            Ok(summary) => summary,
            Err(error) => {
                let _ = self.send_error(&error.to_string());
                return Err(error);
            }
        };
        if let Err(error) = StageSummary::verify_pair(upstream_summary, &downstream_summary) {
            let _ = self.send_error(&error.to_string());
            return Err(error);
        }

        if constant_time_eq(&server_nonce, &client_nonce) {
            server_nonce[0] ^= 0x01;
        }
        let up_bytes = upstream_summary.encode()?;
        let server_mac = secret.mac(
            b"flare-stage-server-hello-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                &up_bytes,
                down_bytes,
            ],
        );

        let mut reply = Vec::with_capacity(8 + 4 + 32 + 4 + up_bytes.len() + 32);
        reply.extend_from_slice(&MAGIC);
        write_u32(&mut reply, PROTOCOL_VERSION);
        reply.extend_from_slice(&server_nonce);
        write_u32(&mut reply, up_bytes.len() as u32);
        reply.extend_from_slice(&up_bytes);
        reply.extend_from_slice(&server_mac);
        self.send_control(TAG_HELLO_SERVER, &reply)?;

        let (confirm_tag, confirm_body) = self.recv_control(HANDSHAKE_TIMEOUT)?;
        if confirm_tag == TAG_ERROR {
            return Err(stage_err(format!(
                "downstream stage aborted handshake: {}",
                decode_error_body(&confirm_body)
            )));
        }
        if confirm_tag != TAG_HELLO_CONFIRM {
            return Err(stage_err(format!(
                "expected downstream handshake confirmation {TAG_HELLO_CONFIRM}, received {confirm_tag}"
            )));
        }
        let mut confirm_reader = SliceReader::new(&confirm_body);
        let confirm_mac = confirm_reader.read_array_32()?;
        confirm_reader.finish()?;
        let expected_confirm = secret.mac(
            b"flare-stage-client-confirm-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                &up_bytes,
                down_bytes,
            ],
        );
        if !constant_time_eq(&confirm_mac, &expected_confirm) {
            let err = stage_err("downstream stage handshake confirmation failed");
            let _ = self.send_error("stage handshake confirmation failed");
            return Err(err);
        }
        self.session_key = Some(secret.mac(
            b"flare-stage-session-key-v1",
            &[
                &version_bytes,
                &client_nonce,
                &server_nonce,
                &up_bytes,
                down_bytes,
            ],
        ));
        self.set_timeouts(STEP_TIMEOUT)?;
        Ok(downstream_summary)
    }

    pub(super) fn send_control(&mut self, tag: u8, body: &[u8]) -> Result<()> {
        let len = u32::try_from(body.len())
            .map_err(|_| stage_err("pipeline control message exceeds u32 length"))?;
        self.tx_buf.clear();
        self.tx_buf.reserve(5 + body.len());
        self.tx_buf.push(tag);
        self.tx_buf.extend_from_slice(&len.to_le_bytes());
        self.tx_buf.extend_from_slice(body);
        self.stream.write_all(&self.tx_buf).map_err(io_err)
    }

    pub(super) fn send_error(&mut self, message: &str) -> Result<()> {
        let bytes = truncate_utf8(message, MAX_ERROR_MESSAGE_BYTES);
        self.send_control(TAG_ERROR, bytes)
    }

    pub(super) fn send_step_request_for_slot(
        &mut self,
        seq: u64,
        graph_index: usize,
        graph_name: &str,
        uploads: &[Upload<'_>],
        dst_slot: Option<u8>,
    ) -> Result<()> {
        if uploads.len() > MAX_UPLOADS_PER_STEP {
            return Err(stage_err(format!(
                "step upload count {} exceeds limit {MAX_UPLOADS_PER_STEP}",
                uploads.len()
            )));
        }
        let graph_index_u32 =
            u32::try_from(graph_index).map_err(|_| stage_err("graph index exceeds u32"))?;
        let mut total_payload = 0usize;
        for upload in uploads {
            total_payload = total_payload
                .checked_add(upload.bytes.len())
                .ok_or_else(|| stage_err("step upload payload length overflow"))?;
        }
        if total_payload > MAX_STEP_PAYLOAD_BYTES {
            return Err(stage_err(format!(
                "step upload total bytes {total_payload} exceeds limit {MAX_STEP_PAYLOAD_BYTES}"
            )));
        }

        self.set_timeouts(STEP_TIMEOUT)?;
        self.tx_buf.clear();
        self.tx_buf.extend_from_slice(&[TAG_STEP_REQ, 0, 0, 0, 0]);
        write_u64(&mut self.tx_buf, seq);
        write_u32(&mut self.tx_buf, graph_index_u32);
        write_str(&mut self.tx_buf, graph_name)?;
        write_u32(&mut self.tx_buf, uploads.len() as u32);
        for upload in uploads {
            write_str(&mut self.tx_buf, upload.buffer)?;
            write_u64(&mut self.tx_buf, upload.offset as u64);
            write_u64(&mut self.tx_buf, upload.bytes.len() as u64);
        }
        if let Some(slot) = dst_slot {
            self.tx_buf.push(1);
            self.tx_buf.push(slot);
        } else {
            self.tx_buf.push(0);
        }
        let session_key = self.session_key()?.to_owned();
        let step_mac = hmac_blake2b_256_bytes(
            &session_key,
            b"flare-stage-step-req-v1",
            &[&self.tx_buf[5..]],
        );
        self.tx_buf.extend_from_slice(&step_mac);
        let header_len = self.tx_buf.len() - 5;
        if header_len > MAX_STEP_HEADER_BYTES {
            return Err(stage_err(format!(
                "step request header length {header_len} exceeds limit {MAX_STEP_HEADER_BYTES}"
            )));
        }
        self.tx_buf[1..5].copy_from_slice(&(header_len as u32).to_le_bytes());

        if total_payload <= COALESCE_THRESHOLD_BYTES {
            self.tx_buf.reserve(total_payload);
            for upload in uploads {
                self.tx_buf.extend_from_slice(upload.bytes);
            }
            self.stream.write_all(&self.tx_buf).map_err(io_err)
        } else {
            let mut slices = Vec::with_capacity(1 + uploads.len());
            slices.push(self.tx_buf.as_slice());
            for upload in uploads {
                if !upload.bytes.is_empty() {
                    slices.push(upload.bytes);
                }
            }
            write_all_slices(&mut self.stream, &slices).map_err(io_err)
        }
    }

    #[cfg(test)]
    pub(super) fn send_step_ok(
        &mut self,
        seq: u64,
        graph_index: usize,
        upstream_ns: u64,
        boundary: Option<&BufferReadback>,
    ) -> Result<()> {
        self.send_step_ok_with_gpu(seq, graph_index, upstream_ns, 0, boundary)
    }

    #[cfg(test)]
    pub(super) fn send_step_ok_with_gpu(
        &mut self,
        seq: u64,
        graph_index: usize,
        upstream_ns: u64,
        upstream_gpu_ns: u64,
        boundary: Option<&BufferReadback>,
    ) -> Result<()> {
        self.send_step_ok_for_slot(seq, graph_index, upstream_ns, upstream_gpu_ns, boundary, None)
    }

    #[cfg(test)]
    pub(super) fn send_step_ok_for_slot(
        &mut self,
        seq: u64,
        graph_index: usize,
        upstream_ns: u64,
        upstream_gpu_ns: u64,
        boundary: Option<&BufferReadback>,
        dst_slot: Option<u8>,
    ) -> Result<()> {
        self.send_step_ok_for_slot_borrowed(
            seq,
            graph_index,
            upstream_ns,
            upstream_gpu_ns,
            boundary.map(BoundaryPayload::from),
            dst_slot,
        )
    }

    pub(super) fn send_step_ok_for_slot_borrowed(
        &mut self,
        seq: u64,
        graph_index: usize,
        upstream_ns: u64,
        upstream_gpu_ns: u64,
        boundary: Option<BoundaryPayload<'_>>,
        dst_slot: Option<u8>,
    ) -> Result<()> {
        let graph_index_u32 =
            u32::try_from(graph_index).map_err(|_| stage_err("graph index exceeds u32"))?;
        self.set_timeouts(STEP_TIMEOUT)?;
        self.tx_buf.clear();
        self.tx_buf.extend_from_slice(&[TAG_STEP_OK, 0, 0, 0, 0]);
        write_u64(&mut self.tx_buf, seq);
        write_u32(&mut self.tx_buf, graph_index_u32);
        write_u64(&mut self.tx_buf, upstream_ns);
        write_u64(&mut self.tx_buf, upstream_gpu_ns);
        #[cfg(feature = "roce")]
        let rdma_active = match (boundary, dst_slot, self.rdma_tx.as_mut()) {
            (Some(readback), Some(slot), Some(rdma)) if readback.bytes.len() >= rdma.min_bytes() => {
                if readback.bytes.len() > MAX_BOUNDARY_BYTES {
                    return Err(stage_err(format!(
                        "boundary readback length {} exceeds limit {MAX_BOUNDARY_BYTES}",
                        readback.bytes.len()
                    )));
                }
                let (tx_wire_ns, imm) = if readback
                    .slab_ptr
                    .is_some_and(|ptr| rdma.matches_external_slab(ptr))
                {
                    rdma.send_boundary_slot_inplace(
                        seq,
                        slot,
                        readback.host_offset,
                        readback.bytes.len(),
                    )?
                } else {
                    rdma.send_boundary_slot(seq, slot, readback.bytes)?
                };
                self.tx_buf.push(BOUNDARY_MODE_RDMA);
                write_str(&mut self.tx_buf, readback.buffer_name)?;
                self.tx_buf.push(encode_dtype(readback.dtype));
                write_u32(
                    &mut self.tx_buf,
                    u32::try_from(readback.shape.len())
                        .map_err(|_| stage_err("boundary rank exceeds u32"))?,
                );
                for &dim in readback.shape {
                    write_u64(&mut self.tx_buf, dim as u64);
                }
                write_u64(&mut self.tx_buf, readback.bytes.len() as u64);
                self.tx_buf.push(slot);
                write_u64(&mut self.tx_buf, tx_wire_ns);
                write_u32(&mut self.tx_buf, imm);
                true
            }
            _ => false,
        };
        #[cfg(not(feature = "roce"))]
        let rdma_active = {
            let _ = dst_slot;
            false
        };
        let (mode, payload) = if rdma_active {
            (BOUNDARY_MODE_NONE, None)
        } else {
            let striped = self.striped_tcp.as_ref().filter(|s| s.total_rails() > 1);
            match boundary {
                Some(readback) => {
                    if readback.bytes.len() > MAX_BOUNDARY_BYTES {
                        return Err(stage_err(format!(
                            "boundary readback length {} exceeds limit {MAX_BOUNDARY_BYTES}",
                            readback.bytes.len()
                        )));
                    }
                    let use_striped = striped.is_some()
                        && readback.bytes.len() >= super::transport::STRIPE_THRESHOLD_BYTES;
                    let mode = if use_striped {
                        BOUNDARY_MODE_TCP_STRIPED
                    } else {
                        BOUNDARY_MODE_TCP_SINGLE
                    };
                    self.tx_buf.push(mode);
                    write_str(&mut self.tx_buf, readback.buffer_name)?;
                    self.tx_buf.push(encode_dtype(readback.dtype));
                    write_u32(
                        &mut self.tx_buf,
                        u32::try_from(readback.shape.len())
                            .map_err(|_| stage_err("boundary rank exceeds u32"))?,
                    );
                    for &dim in readback.shape {
                        write_u64(&mut self.tx_buf, dim as u64);
                    }
                    write_u64(&mut self.tx_buf, readback.bytes.len() as u64);
                    if use_striped {
                        self.tx_buf
                            .push(striped.unwrap().total_rails() as u8);
                    }
                    (mode, Some(readback.bytes))
                }
                None => {
                    self.tx_buf.push(BOUNDARY_MODE_NONE);
                    (BOUNDARY_MODE_NONE, None)
                }
            }
        };
        let header_len = self.tx_buf.len() - 5;
        if header_len > MAX_STEP_HEADER_BYTES {
            return Err(stage_err("step reply header exceeds protocol limit"));
        }
        self.tx_buf[1..5].copy_from_slice(&(header_len as u32).to_le_bytes());

        match (mode, payload) {
            (BOUNDARY_MODE_NONE, _) | (_, None) => self.stream.write_all(&self.tx_buf).map_err(io_err),
            (BOUNDARY_MODE_TCP_STRIPED, Some(bytes)) => {
                self.stream.write_all(&self.tx_buf).map_err(io_err)?;
                self.striped_tcp
                    .as_ref()
                    .ok_or_else(|| stage_err("missing striped TCP transport"))?
                    .send_striped(&mut self.stream, seq, bytes)
            }
            (_, Some(bytes)) if bytes.len() <= COALESCE_THRESHOLD_BYTES => {
                self.tx_buf.extend_from_slice(bytes);
                self.stream.write_all(&self.tx_buf).map_err(io_err)?;
                if let Some(striped) = self.striped_tcp.as_ref() {
                    striped.record_primary_tx(bytes.len());
                }
                Ok(())
            }
            (_, Some(bytes)) => {
                let slices = [self.tx_buf.as_slice(), bytes];
                write_all_slices(&mut self.stream, &slices).map_err(io_err)?;
                if let Some(striped) = self.striped_tcp.as_ref() {
                    striped.record_primary_tx(bytes.len());
                }
                Ok(())
            }
        }
    }

    /// Receive a `STEP_OK` reply, validating sequence, graph, and boundary metadata before
    /// reading bulk bytes. Only the first `boundary_bytes` of the reusable buffer
    /// belong to this frame, even if the previous frame was larger.
    #[cfg(test)]
    pub(super) fn recv_step_ok(
        &mut self,
        expected_seq: u64,
        expected_graph_index: usize,
        expected_boundary: Option<&BufferSpec>,
        boundary_dst: &mut impl BoundaryTarget,
    ) -> Result<super::StageTiming> {
        self.recv_step_ok_for_slot(expected_seq, expected_graph_index, expected_boundary, 0, boundary_dst)
    }

    pub(super) fn recv_step_ok_for_slot(
        &mut self,
        expected_seq: u64,
        expected_graph_index: usize,
        expected_boundary: Option<&BufferSpec>,
        #[cfg_attr(not(feature = "roce"), allow(unused_variables))] expected_slot: usize,
        boundary_dst: &mut impl BoundaryTarget,
    ) -> Result<super::StageTiming> {
        let (tag, header) = self.recv_frame_header(STEP_TIMEOUT)?;
        if tag == TAG_ERROR {
            return Err(stage_err(format!(
                "upstream stage failed step {expected_seq}: {}",
                decode_error_body(&header)
            )));
        }
        if tag != TAG_STEP_OK {
            return Err(stage_err(format!(
                "expected upstream step reply {TAG_STEP_OK}, received {tag}"
            )));
        }
        let mut reader = SliceReader::new(&header);
        let seq = reader.read_u64()?;
        let graph_index = reader.read_u32()? as usize;
        if seq != expected_seq {
            return Err(stage_err(format!(
                "upstream stage reply sequence mismatch: expected {expected_seq}, got {seq}"
            )));
        }
        if graph_index != expected_graph_index {
            return Err(stage_err(format!(
                "upstream stage reply graph index mismatch: expected {expected_graph_index}, got {graph_index}"
            )));
        }
        let mut timing = super::StageTiming {
            upstream_ns: reader.read_u64()?,
            upstream_gpu_ns: reader.read_u64()?,
            ..Default::default()
        };
        let boundary_mode = reader.read_u8()?;
        match (boundary_mode, expected_boundary) {
            (BOUNDARY_MODE_NONE, None) => {
                reader.finish()?;
                Ok(timing)
            }
            (BOUNDARY_MODE_TCP_SINGLE | BOUNDARY_MODE_TCP_STRIPED, Some(expected)) => {
                let name = reader.read_str(MAX_NAME_BYTES)?;
                let dtype = decode_dtype(reader.read_u8()?)?;
                let ndim = reader.read_u32()? as usize;
                if ndim == 0 || ndim > MAX_SHAPE_DIMS {
                    return Err(stage_err("upstream boundary tensor rank out of range"));
                }
                let mut shape = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    shape.push(reader.read_usize()?);
                }
                let data_len = reader.read_usize()?;
                let striped_rails = if boundary_mode == BOUNDARY_MODE_TCP_STRIPED {
                    Some(reader.read_u8()? as usize)
                } else {
                    None
                };
                reader.finish()?;
                if name != expected.name
                    || dtype != expected.dtype
                    || shape != expected.shape
                    || data_len != expected.nbytes
                {
                    return Err(stage_err(format!(
                        "upstream boundary metadata mismatch: expected {:?} {:?}{:?} ({} bytes), got {:?} {:?}{:?} ({} bytes)",
                        expected.name,
                        expected.dtype,
                        expected.shape,
                        expected.nbytes,
                        name,
                        dtype,
                        shape,
                        data_len
                    )));
                }
                if data_len > MAX_BOUNDARY_BYTES {
                    return Err(stage_err("upstream boundary exceeds protocol size limit"));
                }
                // Prepare/fault the host target BEFORE starting the wire timing clock (HFI-21).
                let dst = boundary_dst.as_mut_for_write(data_len)?;
                let start = Instant::now();
                if let Some(expected_rails) = striped_rails {
                    let striped = self.striped_tcp.as_ref().ok_or_else(|| {
                        stage_err("upstream sent striped TCP boundary on single-rail link")
                    })?;
                    if striped.total_rails() != expected_rails {
                        return Err(stage_err(format!(
                            "stage striped TCP rail count mismatch: expected {}, got {expected_rails}",
                            striped.total_rails()
                        )));
                    }
                    striped.recv_striped(&mut self.stream, seq, dst)?;
                } else {
                    read_exact_retry(&mut self.stream, dst).map_err(io_err)?;
                    if let Some(striped) = self.striped_tcp.as_ref() {
                        striped.record_primary_rx(data_len);
                    }
                }
                let elapsed = super::elapsed_ns(start);
                timing.boundary_read_ns = elapsed;
                timing.wire_ns = elapsed;
                timing.boundary_bytes = data_len;
                Ok(timing)
            }
            #[cfg(feature = "roce")]
            (BOUNDARY_MODE_RDMA, Some(expected)) => {
                let name = reader.read_str(MAX_NAME_BYTES)?;
                let dtype = decode_dtype(reader.read_u8()?)?;
                let ndim = reader.read_u32()? as usize;
                if ndim == 0 || ndim > MAX_SHAPE_DIMS {
                    return Err(stage_err("upstream boundary tensor rank out of range"));
                }
                let mut shape = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    shape.push(reader.read_usize()?);
                }
                let data_len = reader.read_usize()?;
                let rx_slot = reader.read_u8()?;
                let tx_wire_ns = reader.read_u64()?;
                let wire_imm = reader.read_u32()?;
                reader.finish()?;
                if name != expected.name
                    || dtype != expected.dtype
                    || shape != expected.shape
                    || data_len != expected.nbytes
                {
                    return Err(stage_err(format!(
                        "upstream RDMA boundary metadata mismatch: expected {:?} {:?}{:?} ({} bytes), got {:?} {:?}{:?} ({} bytes)",
                        expected.name,
                        expected.dtype,
                        expected.shape,
                        expected.nbytes,
                        name,
                        dtype,
                        shape,
                        data_len
                    )));
                }
                if usize::from(rx_slot) != expected_slot {
                    return Err(stage_err(format!(
                        "upstream RDMA slot mismatch: expected {expected_slot}, got {rx_slot}"
                    )));
                }
                // Cross-check the wire tag against locally derived `(expected_seq, rx_slot)`.
                let local_imm = super::rdma::encode_rdma_imm(expected_seq, rx_slot);
                if wire_imm != local_imm {
                    return Err(stage_err(format!(
                        "upstream RDMA immediate tag mismatch for step {expected_seq} slot {rx_slot}: expected {local_imm:#x}, got {wire_imm:#x}"
                    )));
                }
                let buf = boundary_dst
                    .as_boundary_buffer_mut()
                    .ok_or_else(|| stage_err("RDMA boundary receive requires BoundaryBuffer"))?;
                let rdma = self
                    .rdma_rx
                    .as_mut()
                    .ok_or_else(|| stage_err("upstream sent RDMA boundary on non-RDMA channel"))?;
                let rx_poll_ns = rdma.wait_boundary_slot(seq, rx_slot, data_len, buf)?;
                timing.boundary_read_ns = rx_poll_ns;
                timing.wire_ns = tx_wire_ns.max(rx_poll_ns);
                timing.boundary_bytes = data_len;
                Ok(timing)
            }
            (BOUNDARY_MODE_NONE, Some(expected)) => Err(stage_err(format!(
                "upstream stage omitted required boundary readback {:?}",
                expected.name
            ))),
            (1.., None) => Err(stage_err(
                "upstream stage sent unexpected boundary readback for non-generation graph",
            )),
            _ => Err(stage_err(format!(
                "invalid upstream step boundary mode {boundary_mode}"
            ))),
        }
    }

    pub(super) fn send_migrate_kv_request(
        &mut self,
        seq: u64,
        pairs: &[(PageId, PageId)],
    ) -> Result<()> {
        if pairs.len() > MAX_MIGRATE_PAIRS {
            return Err(stage_err(format!(
                "KV page migration pair count {} exceeds limit {MAX_MIGRATE_PAIRS}",
                pairs.len()
            )));
        }
        self.set_timeouts(MIGRATE_TIMEOUT)?;
        let mut body = Vec::with_capacity(12 + pairs.len() * 8);
        write_u64(&mut body, seq);
        write_u32(&mut body, pairs.len() as u32);
        for &(src, dst) in pairs {
            write_u32(&mut body, src.0);
            write_u32(&mut body, dst.0);
        }
        self.send_control(TAG_MIGRATE_KV_REQ, &body)
    }

    pub(super) fn send_migrate_kv_ok(&mut self, seq: u64) -> Result<()> {
        self.set_timeouts(MIGRATE_TIMEOUT)?;
        self.send_control(TAG_MIGRATE_KV_OK, &seq.to_le_bytes())
    }

    pub(super) fn recv_migrate_kv_ok(&mut self, expected_seq: u64) -> Result<()> {
        let (tag, body) = self.recv_control(MIGRATE_TIMEOUT)?;
        if tag == TAG_ERROR {
            return Err(stage_err(format!(
                "upstream stage failed KV page migration {expected_seq}: {}",
                decode_error_body(&body)
            )));
        }
        if tag != TAG_MIGRATE_KV_OK {
            return Err(stage_err(format!(
                "expected upstream KV migration reply {TAG_MIGRATE_KV_OK}, received {tag}"
            )));
        }
        let mut reader = SliceReader::new(&body);
        let seq = reader.read_u64()?;
        reader.finish()?;
        if seq != expected_seq {
            return Err(stage_err(format!(
                "upstream KV migration reply sequence mismatch: expected {expected_seq}, got {seq}"
            )));
        }
        Ok(())
    }

    pub(super) fn send_drain_request(&mut self, seq: u64) -> Result<()> {
        self.set_timeouts(DRAIN_TIMEOUT)?;
        self.send_control(TAG_DRAIN_REQ, &seq.to_le_bytes())
    }

    pub(super) fn send_drain_ok(&mut self, seq: u64) -> Result<()> {
        self.set_timeouts(DRAIN_TIMEOUT)?;
        self.send_control(TAG_DRAIN_OK, &seq.to_le_bytes())
    }

    pub(super) fn recv_drain_ok(&mut self, expected_seq: u64) -> Result<()> {
        let (tag, body) = self.recv_control(DRAIN_TIMEOUT)?;
        if tag == TAG_ERROR {
            return Err(stage_err(format!(
                "upstream stage failed drain: {}",
                decode_error_body(&body)
            )));
        }
        if tag != TAG_DRAIN_OK {
            return Err(stage_err(format!(
                "expected upstream drain reply {TAG_DRAIN_OK}, received {tag}"
            )));
        }
        let mut reader = SliceReader::new(&body);
        let seq = reader.read_u64()?;
        reader.finish()?;
        if seq != expected_seq {
            return Err(stage_err(format!(
                "upstream drain reply sequence mismatch: expected {expected_seq}, got {seq}"
            )));
        }
        Ok(())
    }

    /// Wait for the next upstream request header while waking periodically to observe `stop`.
    /// Returns `Ok(None)` when `stop` becomes true while idle between messages.
    pub(super) fn recv_request_header_or_stop(
        &mut self,
        stop: &AtomicBool,
    ) -> Result<Option<(u8, Vec<u8>)>> {
        let mut prefix = [0u8; 5];
        self.stream
            .set_read_timeout(Some(READ_IDLE_POLL_TIMEOUT))
            .map_err(io_err)?;
        let mut read_prefix = 0usize;
        loop {
            if stop.load(Ordering::Relaxed) && read_prefix == 0 {
                return Ok(None);
            }
            match self.stream.read(&mut prefix[read_prefix..]) {
                Ok(0) => {
                    if read_prefix == 0 {
                        return Err(stage_err("downstream stage closed connection before drain"));
                    }
                    return Err(stage_err("truncated pipeline request envelope"));
                }
                Ok(n) => {
                    read_prefix += n;
                    if read_prefix == prefix.len() {
                        break;
                    }
                    self.stream
                        .set_read_timeout(Some(STEP_TIMEOUT))
                        .map_err(io_err)?;
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error)
                    if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut)
                        && read_prefix == 0 =>
                {
                    continue;
                }
                Err(error) => return Err(io_err(error)),
            }
        }
        self.stream
            .set_read_timeout(Some(STEP_TIMEOUT))
            .map_err(io_err)?;
        let tag = prefix[0];
        let header_len = u32::from_le_bytes([prefix[1], prefix[2], prefix[3], prefix[4]]) as usize;
        let max_len = max_header_len_for_tag(tag)?;
        if header_len > max_len {
            return Err(stage_err(format!(
                "pipeline frame length {header_len} exceeds limit {max_len} for tag {tag}"
            )));
        }
        let mut header = vec![0u8; header_len];
        read_exact_retry(&mut self.stream, &mut header).map_err(io_err)?;
        Ok(Some((tag, header)))
    }

    /// Read exact bulk payload bytes following a validated `STEP_REQ` header.
    pub(super) fn read_payload_exact(&mut self, dst: &mut Vec<u8>, total_len: usize) -> Result<()> {
        if total_len > MAX_STEP_PAYLOAD_BYTES {
            return Err(stage_err("step upload payload exceeds protocol limit"));
        }
        self.stream
            .set_read_timeout(Some(STEP_TIMEOUT))
            .map_err(io_err)?;
        dst.resize(total_len, 0);
        read_exact_retry(&mut self.stream, dst).map_err(io_err)
    }

    #[cfg(feature = "server")]
    pub(super) fn prefix_request(&mut self, request: &[u8]) -> Result<Vec<u8>> {
        if request.len() > MAX_STEP_HEADER_BYTES {
            return Err(stage_err(
                "prefix metadata exceeds the stage control frame limit",
            ));
        }
        self.send_control(TAG_PREFIX_REQ, request)?;
        let (tag, body) = self.recv_control(STEP_TIMEOUT)?;
        match tag {
            TAG_PREFIX_OK => Ok(body),
            TAG_ERROR => Err(stage_err(format!(
                "upstream prefix store failed: {}",
                decode_error_body(&body)
            ))),
            _ => Err(stage_err("unexpected prefix store reply")),
        }
    }

    pub(super) fn recv_control(&mut self, timeout: Duration) -> Result<(u8, Vec<u8>)> {
        self.recv_frame_header(timeout)
    }

    pub(super) fn recv_frame_header(&mut self, timeout: Duration) -> Result<(u8, Vec<u8>)> {
        self.stream
            .set_read_timeout(Some(timeout))
            .map_err(io_err)?;
        let mut prefix = [0u8; 5];
        read_exact_retry(&mut self.stream, &mut prefix).map_err(io_err)?;
        let tag = prefix[0];
        let header_len = u32::from_le_bytes([prefix[1], prefix[2], prefix[3], prefix[4]]) as usize;
        let max_len = max_header_len_for_tag(tag)?;
        if header_len > max_len {
            return Err(stage_err(format!(
                "pipeline frame length {header_len} exceeds limit {max_len} for tag {tag}"
            )));
        }
        let mut header = vec![0u8; header_len];
        read_exact_retry(&mut self.stream, &mut header).map_err(io_err)?;
        Ok((tag, header))
    }
}

/// Parse and validate a `STEP_REQ` header against the local upstream manifest before reading
/// any bulk upload bytes off the wire.
pub(super) fn decode_and_validate_step_header(
    header: &[u8],
    session_key: &[u8; 32],
    expected_seq: u64,
    manifest: &ExecutionManifest,
) -> Result<StepRequestHeader> {
    if header.len() < 32 {
        return Err(stage_err("truncated stage step request header"));
    }
    let (body, rx_mac) = header.split_at(header.len() - 32);
    let rx_arr: &[u8; 32] = rx_mac
        .try_into()
        .map_err(|_| stage_err("invalid step request MAC length"))?;
    let expected_mac = hmac_blake2b_256_bytes(session_key, b"flare-stage-step-req-v1", &[body]);
    if !constant_time_eq(rx_arr, &expected_mac) {
        return Err(stage_err("stage step request authentication failed"));
    }
    let mut reader = SliceReader::new(body);
    let seq = reader.read_u64()?;
    if seq != expected_seq {
        return Err(stage_err(format!(
            "upstream stage sequence mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    let graph_index = reader.read_u32()? as usize;
    let graph_name = reader.read_str(MAX_NAME_BYTES)?;
    let graph = manifest.graphs.get(graph_index).ok_or_else(|| {
        stage_err(format!(
            "upstream step graph index {graph_index} out of range"
        ))
    })?;
    if graph.name != graph_name {
        return Err(stage_err(format!(
            "upstream step graph name mismatch at index {graph_index}: expected {:?}, got {:?}",
            graph.name, graph_name
        )));
    }

    let upload_count = reader.read_u32()? as usize;
    if upload_count > MAX_UPLOADS_PER_STEP {
        return Err(stage_err(format!(
            "upstream step upload count {upload_count} exceeds limit {MAX_UPLOADS_PER_STEP}"
        )));
    }

    let mut spans = Vec::with_capacity(upload_count);
    let mut total_payload = 0usize;
    let mut saw_pending = false;
    let max_frame_bytes = manifest.input_frame_bytes.min(MAX_STEP_PAYLOAD_BYTES);
    let mut seen_ranges: Vec<(&str, usize, usize)> = Vec::with_capacity(upload_count);

    for _ in 0..upload_count {
        let buffer = reader.read_str(MAX_NAME_BYTES)?;
        let offset = reader.read_usize()?;
        let data_len = reader.read_usize()?;
        if matches!(buffer.as_str(), "frame_index" | "submission_sequence") {
            return Err(stage_err(format!(
                "step request attempted to override reserved input {buffer:?}"
            )));
        }
        if buffer.starts_with(PIPELINE_IN_PREFIX) || buffer.starts_with(PIPELINE_OUT_PREFIX) {
            return Err(stage_err(format!(
                "step request supplied forbidden pipeline buffer {buffer:?}"
            )));
        }
        let binding = graph
            .input_bindings
            .iter()
            .find(|item| item.buffer_name == buffer)
            .ok_or_else(|| {
                stage_err(format!(
                    "step upload {buffer:?} is not bound by upstream graph {:?}",
                    graph.name
                ))
            })?;
        let descriptor = manifest.buffer(&buffer)?;
        let end_in_binding = offset
            .checked_add(data_len)
            .ok_or_else(|| stage_err(format!("step upload {buffer:?} offset+length overflow")))?;
        if data_len == 0
            || offset % descriptor.dtype.size() != 0
            || data_len % descriptor.dtype.size() != 0
            || end_in_binding > binding.nbytes
        {
            return Err(stage_err(format!(
                "step upload {buffer:?} offset={offset} len={data_len} is invalid for binding size {}",
                binding.nbytes
            )));
        }
        if buffer == PIPELINE_PENDING_BUFFER {
            if graph.kind != GraphKind::Decode {
                return Err(stage_err(format!(
                    "non-Decode graph {:?} received forbidden {PIPELINE_PENDING_BUFFER} upload",
                    graph.name
                )));
            }
            if offset != 0 || data_len != binding.nbytes {
                return Err(stage_err(format!(
                    "{PIPELINE_PENDING_BUFFER} upload must cover full buffer (offset 0, {} bytes)",
                    binding.nbytes
                )));
            }
            saw_pending = true;
        }
        for &(prev_buf, prev_start, prev_end) in &seen_ranges {
            if prev_buf == binding.buffer_name.as_str()
                && prev_start < end_in_binding
                && offset < prev_end
            {
                return Err(stage_err(format!(
                    "step request contains overlapping uploads for {buffer:?}"
                )));
            }
        }
        seen_ranges.push((binding.buffer_name.as_str(), offset, end_in_binding));

        let payload_start = total_payload;
        let payload_end = total_payload
            .checked_add(data_len)
            .ok_or_else(|| stage_err("step upload total payload overflow"))?;
        if payload_end > max_frame_bytes {
            return Err(stage_err(format!(
                "step upload payload {payload_end} exceeds frame budget {max_frame_bytes}"
            )));
        }
        total_payload = payload_end;
        spans.push(ReceivedUploadSpan {
            buffer,
            offset,
            start: payload_start,
            end: payload_end,
        });
    }
    let dst_slot = match reader.read_u8()? {
        0 => None,
        1 => {
            let slot = reader.read_u8()?;
            if slot >= 3 {
                return Err(stage_err(format!(
                    "invalid downstream RDMA boundary slot {slot}"
                )));
            }
            Some(slot)
        }
        other => {
            return Err(stage_err(format!(
                "invalid step request dst_slot presence byte {other}"
            )));
        }
    };
    reader.finish()?;

    if graph.kind == GraphKind::Decode && !saw_pending {
        return Err(stage_err(format!(
            "upstream Decode graph {:?} requires {PIPELINE_PENDING_BUFFER} upload",
            graph.name
        )));
    }

    Ok(StepRequestHeader {
        seq,
        graph_index,
        spans,
        total_payload_bytes: total_payload,
        dst_slot,
    })
}

/// Parse and validate a `MIGRATE_KV_REQ` message against the stage's cache geometry.
pub(super) fn decode_migrate_kv_request(
    body: &[u8],
    expected_seq: u64,
    page_capacity: Option<u64>,
) -> Result<(u64, Vec<(PageId, PageId)>)> {
    let capacity = page_capacity.ok_or_else(|| {
        stage_err("KV page migration requested on a stage without cache geometry")
    })?;
    let mut reader = SliceReader::new(body);
    let seq = reader.read_u64()?;
    if seq != expected_seq {
        return Err(stage_err(format!(
            "upstream KV migration sequence mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    let count = reader.read_u32()? as usize;
    let max_pairs = usize::try_from(capacity)
        .unwrap_or(MAX_MIGRATE_PAIRS)
        .min(MAX_MIGRATE_PAIRS);
    if count > max_pairs {
        return Err(stage_err(format!(
            "KV page migration pair count {count} exceeds capacity {max_pairs}"
        )));
    }
    let mut pairs = Vec::with_capacity(count);
    let mut seen_dsts = HashSet::with_capacity(count);
    for _ in 0..count {
        let src = reader.read_u32()?;
        let dst = reader.read_u32()?;
        if u64::from(src) >= capacity || u64::from(dst) >= capacity {
            return Err(stage_err(format!(
                "KV page migration pair ({src}, {dst}) exceeds page_capacity {capacity}"
            )));
        }
        if !seen_dsts.insert(dst) {
            return Err(stage_err(format!(
                "KV page migration contains duplicate destination page {dst}"
            )));
        }
        pairs.push((PageId(src), PageId(dst)));
    }
    reader.finish()?;
    if pairs.iter().any(|(src, _)| seen_dsts.contains(&src.0)) {
        return Err(stage_err("KV page migration source and destination sets overlap"));
    }
    Ok((seq, pairs))
}

/// Parse a `DRAIN_REQ` message and validate sequence monotonicity.
pub(super) fn decode_drain_request(body: &[u8], expected_seq: u64) -> Result<u64> {
    let mut reader = SliceReader::new(body);
    let seq = reader.read_u64()?;
    reader.finish()?;
    if seq != expected_seq {
        return Err(stage_err(format!(
            "upstream drain sequence mismatch: expected {expected_seq}, got {seq}"
        )));
    }
    Ok(seq)
}

fn decode_error_body(body: &[u8]) -> String {
    let bounded = &body[..body.len().min(MAX_ERROR_MESSAGE_BYTES)];
    String::from_utf8_lossy(bounded).into_owned()
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &[u8] {
    if text.len() <= max_bytes {
        return text.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text.as_bytes()[..end]
}

pub(super) trait BoundaryTarget {
    fn as_mut_for_write(&mut self, data_len: usize) -> Result<&mut [u8]>;
    #[cfg(feature = "roce")]
    fn as_boundary_buffer_mut(&mut self) -> Option<&mut super::numa::BoundaryBuffer>;
}

impl BoundaryTarget for Vec<u8> {
    fn as_mut_for_write(&mut self, data_len: usize) -> Result<&mut [u8]> {
        // Alternating short decode and long prefill frames must not
        // zero the entire prefill buffer before each receive.
        if self.len() < data_len {
            self.resize(data_len, 0);
        }
        Ok(&mut self[..data_len])
    }

    #[cfg(feature = "roce")]
    fn as_boundary_buffer_mut(&mut self) -> Option<&mut super::numa::BoundaryBuffer> {
        None
    }
}

impl BoundaryTarget for super::numa::BoundaryBuffer {
    fn as_mut_for_write(&mut self, data_len: usize) -> Result<&mut [u8]> {
        super::numa::BoundaryBuffer::as_mut_for_write(self, data_len)
    }

    #[cfg(feature = "roce")]
    fn as_boundary_buffer_mut(&mut self) -> Option<&mut super::numa::BoundaryBuffer> {
        Some(self)
    }
}

fn max_header_len_for_tag(tag: u8) -> Result<usize> {
    match tag {
        TAG_HELLO_CLIENT | TAG_HELLO_SERVER => Ok(MAX_HANDSHAKE_FRAME_BYTES),
        TAG_HELLO_CONFIRM => Ok(32),
        TAG_STEP_REQ | TAG_STEP_OK => Ok(MAX_STEP_HEADER_BYTES),
        TAG_MIGRATE_KV_REQ => Ok(MAX_MIGRATE_HEADER_BYTES),
        TAG_PREFIX_REQ | TAG_PREFIX_OK => Ok(MAX_STEP_HEADER_BYTES),
        TAG_DATA_SETUP_REQ | TAG_DATA_SETUP_OK => Ok(65_536),
        TAG_DATA_SETUP_CONFIRM => Ok(33),
        TAG_MIGRATE_KV_OK | TAG_DRAIN_REQ | TAG_DRAIN_OK => Ok(8),
        TAG_ERROR => Ok(MAX_ERROR_MESSAGE_BYTES),
        _ => Err(stage_err(format!("unknown pipeline protocol tag {tag}"))),
    }
}

pub(super) fn read_exact_retry(stream: &mut TcpStream, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        match stream.read(buf) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "peer closed stage connection unexpectedly",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

pub(super) fn write_all_slices(stream: &mut TcpStream, slices: &[&[u8]]) -> std::io::Result<()> {
    let mut index = 0usize;
    let mut offset = 0usize;
    while index < slices.len() {
        while index < slices.len() && offset >= slices[index].len() {
            index += 1;
            offset = 0;
        }
        if index >= slices.len() {
            break;
        }
        let mut io_slices = [IoSlice::new(&[]); 32];
        let mut count = 0usize;
        let mut scan = index;
        let mut scan_off = offset;
        while scan < slices.len() && count < io_slices.len() {
            if scan_off < slices[scan].len() {
                io_slices[count] = IoSlice::new(&slices[scan][scan_off..]);
                count += 1;
            }
            scan += 1;
            scan_off = 0;
        }
        match stream.write_vectored(&io_slices[..count]) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "stage TCP stream wrote zero bytes",
                ));
            }
            Ok(mut written) => {
                while written > 0 && index < slices.len() {
                    let avail = slices[index].len() - offset;
                    if written >= avail {
                        written -= avail;
                        index += 1;
                        offset = 0;
                    } else {
                        offset += written;
                        written = 0;
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(())
}
