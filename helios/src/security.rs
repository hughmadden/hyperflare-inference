/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared defense-in-depth security primitives for Helios ingress, parsing,
//! schema admission, multimodal pre-validation, and per-caller isolation.

#[cfg(feature = "server")]
use axum::http::{HeaderMap, HeaderName, StatusCode};
#[cfg(feature = "frontend")]
use serde_json::Value;

/// Maximum JSON container (`{` / `[`) nesting depth accepted on HTTP/WS ingress.
pub const MAX_JSON_NESTING_DEPTH: usize = 64;
/// Maximum `$ref` resolution hops allowed inside a JSON schema.
pub const MAX_SCHEMA_REF_HOPS: usize = 32;
/// Maximum byte length of a `pattern` or `patternProperties` key regex in a schema.
pub const MAX_SCHEMA_PATTERN_BYTES: usize = 4096;
/// Maximum number of images accepted in a single multimodal request.
pub const MAX_IMAGES_PER_REQUEST: usize = 64;
/// Maximum total tool calls / tool results accepted in a single DeepSeek conversation.
pub const MAX_DEEPSEEK_TOOL_MESSAGES: usize = 1024;
/// Maximum contiguous single-class run length fed in one shot to the Oniguruma pre-tokenizer.
pub const MAX_TOKENIZER_HOMOGENEOUS_RUN_CHARS: usize = 65_536;

/// Private `serde_json` marker used when `raw_value` is enabled.
/// Rejecting it at ingress prevents parser-differential bypasses (N9) and
/// depth-limit bypasses (N10).
#[cfg(feature = "server")]
const SERDE_RAW_VALUE_MARKER: &str = "$serde_json::private::RawValue";
/// Reserved namespace prefix for owner-isolated prefix cache salts (Item 2).
pub const OWNER_CACHE_SALT_PREFIX: &str = "flare.owner.v1:";
#[cfg(feature = "server")]
const RAW_OWNER_SALT_ESCAPE_PREFIX: &str = "flare.raw.owner.v1:";

/// Constant-time byte-slice comparison.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .fold(0u8, |diff, (x, y)| diff | (x ^ y))
            == 0
}

/// Generates a 128-bit OS CSPRNG-backed identifier formatted as `{prefix}{32 hex}`,
/// returning an error instead of panicking if the OS CSPRNG is unavailable.
#[cfg(feature = "server")]
pub fn try_random_id(prefix: &str) -> std::result::Result<String, &'static str> {
    use ring::rand::{SecureRandom, SystemRandom};
    let mut bytes = [0u8; 16];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| "system randomness unavailable")?;
    Ok(format!("{prefix}{:032x}", u128::from_be_bytes(bytes)))
}

/// Generates a 128-bit OS CSPRNG-backed identifier formatted as `{prefix}{32 hex}`.
#[cfg(feature = "server")]
pub fn random_id(prefix: &str) -> String {
    try_random_id(prefix).expect("OS CSPRNG unavailable for request/resource ID generation")
}

/// Generates 32 bytes of OS CSPRNG entropy (used for ephemeral anonymous owners).
#[cfg(feature = "server")]
pub fn random_bytes_32() -> [u8; 32] {
    use ring::rand::{SecureRandom, SystemRandom};
    let mut bytes = [0u8; 32];
    SystemRandom::new()
        .fill(&mut bytes)
        .expect("OS CSPRNG unavailable");
    bytes
}

/// Canonical caller ownership scope used to isolate stored responses (`N1`),
/// videos, custom voices, prefix cache roots (`Item 2`), and image `InputStore` entries.
#[cfg(feature = "server")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallerOwner {
    /// Authenticated or proxy-attributed caller with a stable 256-bit fingerprint.
    Scoped([u8; 32]),
    /// Ephemeral single-request owner (when `--owner-header` is configured but absent).
    /// Never matches any other request, including another `Ephemeral` owner.
    Ephemeral([u8; 32]),
    /// Unauthenticated caller when neither `--owner-header` nor an auth header is present.
    Unauthenticated,
}

#[cfg(feature = "server")]
impl CallerOwner {
    /// Derives caller ownership from HTTP headers.
    ///
    /// Precedence:
    /// 1. If `owner_header` (`--owner-header`) is configured:
    ///    - Exactly one non-empty valid UTF-8 header value -> `Scoped(SHA256(domain || val))`.
    ///    - Missing, empty, non-UTF-8, or duplicate header -> `Ephemeral(CSPRNG)` (fail closed).
    /// 2. Otherwise (no `--owner-header`):
    ///    - Non-empty `Authorization` or `x-api-key` -> `Scoped(SHA256(domain || auth_bytes))`.
    ///    - Neither present -> `Unauthenticated`.
    pub fn from_headers(headers: &HeaderMap, owner_header: Option<&HeaderName>) -> Self {
        use sha2::{Digest, Sha256};
        if let Some(name) = owner_header {
            let mut values = headers.get_all(name).iter();
            let Some(first) = values.next() else {
                return Self::Ephemeral(random_bytes_32());
            };
            if values.next().is_some() {
                // Reject header smuggling via duplicate owner headers by failing closed.
                return Self::Ephemeral(random_bytes_32());
            }
            let Ok(text) = first.to_str() else {
                return Self::Ephemeral(random_bytes_32());
            };
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Self::Ephemeral(random_bytes_32());
            }
            let mut hasher = Sha256::new();
            hasher.update(b"flare.owner.header.v1\0");
            hasher.update(name.as_str().as_bytes());
            hasher.update(b"\0");
            hasher.update(trimmed.as_bytes());
            return Self::Scoped(hasher.finalize().into());
        }

        let auth = headers
            .get(axum::http::header::AUTHORIZATION)
            .filter(|v| !v.as_bytes().is_empty())
            .map(|v| (b"auth\0".as_slice(), v.as_bytes()));
        let api_key = headers
            .get("x-api-key")
            .filter(|v| !v.as_bytes().is_empty())
            .map(|v| (b"x-api-key\0".as_slice(), v.as_bytes()));
        if let Some((tag, raw)) = auth.or(api_key) {
            let mut hasher = Sha256::new();
            hasher.update(b"flare.owner.auth.v1\0");
            hasher.update(tag);
            hasher.update(raw);
            return Self::Scoped(hasher.finalize().into());
        }
        Self::Unauthenticated
    }

    /// Derives caller ownership directly from an Ed25519-verified Signed QoS v1
    /// grant subject, ignoring unsigned HTTP headers (`Item 2`, `N1`, `N7`).
    ///
    /// Uses a dedicated domain separator so signed-QoS subjects never collide
    /// with header-derived or API-key-derived owners. Empty subjects fail closed
    /// to an ephemeral single-request owner.
    pub fn from_signed_subject(subject: &[u8]) -> Self {
        if subject.is_empty() {
            return Self::Ephemeral(random_bytes_32());
        }
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(b"flare.owner.qos_subject.v1\0");
        hasher.update(subject);
        Self::Scoped(hasher.finalize().into())
    }

    /// Returns `true` iff `self` owns a resource stored under `resource_owner`.
    pub fn owns(&self, resource_owner: &Self) -> bool {
        match (self, resource_owner) {
            (Self::Scoped(a), Self::Scoped(b)) => constant_time_eq(a, b),
            (Self::Unauthenticated, Self::Unauthenticated) => true,
            _ => false,
        }
    }

    /// Returns an optional 32-byte server-side cache isolation salt for prefix
    /// caching and `InputStore` image caching.
    ///
    /// - `Scoped(fp)` -> `Some(fp)` (isolates distinct callers/keys; preserves 100%
    ///   within-caller cache hits).
    /// - `Ephemeral(fp)` -> `Some(fp)` (anonymous/unattributed requests never share cache).
    /// - `Unauthenticated` -> `None` (preserves single-user unauthenticated local mode).
    pub fn cache_salt_bytes(&self) -> Option<[u8; 32]> {
        match self {
            Self::Scoped(fp) | Self::Ephemeral(fp) => Some(*fp),
            Self::Unauthenticated => None,
        }
    }

    /// Encodes a non-sensitive hex fingerprint for on-disk owner sidecar persistence
    /// (`VideoStore` / `VoiceStore`). Returns `None` for `Unauthenticated`.
    pub fn persistence_tag(&self) -> Option<String> {
        let bytes = match self {
            Self::Scoped(fp) => fp,
            Self::Ephemeral(fp) => fp,
            Self::Unauthenticated => return None,
        };
        let mut out = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        Some(out)
    }

    /// Restores a `CallerOwner` from an on-disk persistence tag.
    pub fn from_persistence_tag(tag: Option<&str>) -> Self {
        let Some(hex) = tag else {
            return Self::Unauthenticated;
        };
        if hex.len() != 64 {
            return Self::Ephemeral(random_bytes_32());
        }
        let mut out = [0u8; 32];
        for (i, slot) in out.iter_mut().enumerate() {
            let Ok(byte) = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16) else {
                return Self::Ephemeral(random_bytes_32());
            };
            *slot = byte;
        }
        Self::Scoped(out)
    }
}

/// Combines a server-verified per-owner salt (`owner_salt`) with an optional
/// client-supplied `cache_salt`, ensuring clients can partition within their own
/// namespace but can never collide with or escape another owner's namespace (Item 2).
#[cfg(feature = "server")]
pub fn combine_owner_cache_salt(
    owner_salt: Option<[u8; 32]>,
    client_salt: Option<&str>,
) -> Option<String> {
    let client = client_salt.filter(|s| !s.is_empty());
    let Some(owner) = owner_salt else {
        return client.map(|s| {
            if s.starts_with(OWNER_CACHE_SALT_PREFIX) || s.starts_with(RAW_OWNER_SALT_ESCAPE_PREFIX)
            {
                format!("{RAW_OWNER_SALT_ESCAPE_PREFIX}{s}")
            } else {
                s.to_owned()
            }
        });
    };
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"flare.owner.prefix.v1\0");
    hasher.update(owner);
    match client {
        Some(c) => {
            hasher.update([1u8]);
            hasher.update((c.len() as u64).to_le_bytes());
            hasher.update(c.as_bytes());
        }
        None => hasher.update([0u8]),
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(OWNER_CACHE_SALT_PREFIX.len() + 64);
    out.push_str(OWNER_CACHE_SALT_PREFIX);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    Some(out)
}

/// Bounded-chunk `&[u8]` reader that enforces a wall-clock deadline on every
/// pull (`Item 13`). Prevents `flate2`/`miniz_oxide` from looping indefinitely
/// inside a single `read()` call over millions of empty Huffman blocks.
#[cfg(feature = "server")]
pub struct DeadlineSliceReader<'a> {
    slice: &'a [u8],
    pos: usize,
    started: std::time::Instant,
    deadline: std::time::Duration,
}

#[cfg(feature = "server")]
impl<'a> DeadlineSliceReader<'a> {
    pub fn new(slice: &'a [u8], deadline: std::time::Duration) -> Self {
        Self {
            slice,
            pos: 0,
            started: std::time::Instant::now(),
            deadline,
        }
    }
}

#[cfg(feature = "server")]
impl std::io::Read for DeadlineSliceReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.started.elapsed() > self.deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "compressed request body decompression timed out",
            ));
        }
        let rem = &self.slice[self.pos..];
        if rem.is_empty() {
            return Ok(0);
        }
        let n = rem.len().min(buf.len()).min(8 * 1024);
        buf[..n].copy_from_slice(&rem[..n]);
        self.pos += n;
        Ok(n)
    }
}

/// Decompresses an inbound HTTP body with both a decoded byte limit and a strict
/// wall-clock deadline (`Item 13`: blocks empty-Huffman-block CPU bombs in `miniz_oxide`).
#[cfg(feature = "server")]
pub fn read_decompressed_bounded(
    mut reader: impl std::io::Read,
    limit: usize,
    deadline: std::time::Duration,
) -> Result<Vec<u8>, (StatusCode, String)> {
    let started = std::time::Instant::now();
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    let mut iterations: usize = 0;
    loop {
        iterations += 1;
        if (iterations & 0x0f) == 0 && started.elapsed() > deadline {
            return Err((
                StatusCode::REQUEST_TIMEOUT,
                "compressed request body decompression timed out".into(),
            ));
        }
        let n = reader.read(&mut chunk).map_err(|e| {
            if e.kind() == std::io::ErrorKind::TimedOut {
                (
                    StatusCode::REQUEST_TIMEOUT,
                    "compressed request body decompression timed out".into(),
                )
            } else {
                (
                    StatusCode::BAD_REQUEST,
                    format!("invalid compressed request: {e}"),
                )
            }
        })?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > limit {
            return Err((
                StatusCode::PAYLOAD_TOO_LARGE,
                "decoded request exceeds body limit".into(),
            ));
        }
        out.extend_from_slice(&chunk[..n]);
        if started.elapsed() > deadline {
            return Err((
                StatusCode::REQUEST_TIMEOUT,
                "compressed request body decompression timed out".into(),
            ));
        }
    }
    Ok(out)
}

/// Pre-parse `O(N)` zero-recursion JSON safety scanner.
///
/// Enforces two invariants *before* `serde_json::from_slice` runs:
/// 1. Container (`{` / `[`) nesting depth never exceeds `max_depth`.
/// 2. No JSON string literal (literal or `\uXXXX`-escaped) equals
///    `"$serde_json::private::RawValue"`, blocking both N9 parser-differential
///    bypasses and N10 nesting-limit bypasses.
#[cfg(feature = "server")]
pub fn validate_json_safety(bytes: &[u8], max_depth: usize) -> Result<(), (StatusCode, String)> {
    const MARKER_BYTES: &[u8] = SERDE_RAW_VALUE_MARKER.as_bytes();
    let mut depth: usize = 0;
    let mut i: usize = 0;
    let n = bytes.len();

    while i < n {
        let b = bytes[i];
        match b {
            b'"' => {
                i += 1;
                // Incrementally compare the unescaped string content against MARKER_BYTES
                // without allocating.
                let mut matched: usize = 0;
                let mut still_matching = true;
                while i < n {
                    let c = bytes[i];
                    if c == b'"' {
                        i += 1;
                        if still_matching && matched == MARKER_BYTES.len() {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                "request JSON contains disallowed private marker".into(),
                            ));
                        }
                        break;
                    }
                    if c == b'\\' {
                        i += 1;
                        if i >= n {
                            break;
                        }
                        let esc = bytes[i];
                        i += 1;
                        let decoded_byte: Option<u8> = match esc {
                            b'"' => Some(b'"'),
                            b'\\' => Some(b'\\'),
                            b'/' => Some(b'/'),
                            b'b' => Some(0x08),
                            b'f' => Some(0x0c),
                            b'n' => Some(b'\n'),
                            b'r' => Some(b'\r'),
                            b't' => Some(b'\t'),
                            b'u' => {
                                if i + 4 <= n {
                                    let hex = &bytes[i..i + 4];
                                    i += 4;
                                    parse_hex4(hex).and_then(|cp| (cp < 0x80).then_some(cp as u8))
                                } else {
                                    i = n;
                                    None
                                }
                            }
                            _ => None,
                        };
                        if still_matching {
                            if let Some(db) = decoded_byte
                                && matched < MARKER_BYTES.len()
                                && MARKER_BYTES[matched] == db
                            {
                                matched += 1;
                            } else {
                                still_matching = false;
                            }
                        }
                    } else {
                        i += 1;
                        if still_matching {
                            if matched < MARKER_BYTES.len() && MARKER_BYTES[matched] == c {
                                matched += 1;
                            } else {
                                still_matching = false;
                            }
                        }
                    }
                }
            }
            b'{' | b'[' => {
                depth += 1;
                if depth > max_depth {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        format!("JSON nesting depth exceeds maximum of {max_depth}"),
                    ));
                }
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "server")]
fn parse_hex4(bytes: &[u8]) -> Option<u16> {
    let mut val: u16 = 0;
    for &b in bytes {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return None,
        };
        val = (val << 4) | digit;
    }
    Some(val)
}

/// Pushes schema-valued child nodes from a JSON Schema object onto `out`.
///
/// Crucially, keys inside `"properties"` / `"patternProperties"` are user property
/// names (e.g. a property literally named `"$defs"`), so their *value schemas* are
/// always traversed rather than skipped (`P1-S2-1`).
#[cfg(feature = "frontend")]
fn push_schema_children<'a>(
    map: &'a serde_json::Map<String, Value>,
    include_defs: bool,
    out: &mut Vec<&'a Value>,
) {
    for (k, v) in map {
        match k.as_str() {
            "properties" | "patternProperties" => {
                if let Value::Object(entries) = v {
                    for child in entries.values() {
                        out.push(child);
                    }
                }
            }
            "$defs" | "definitions" => {
                if include_defs
                    && let Value::Object(entries) = v
                {
                    for child in entries.values() {
                        out.push(child);
                    }
                }
            }
            "anyOf" | "oneOf" | "allOf" | "prefixItems" => {
                if let Value::Array(items) = v {
                    for item in items {
                        out.push(item);
                    }
                }
            }
            "items" => match v {
                Value::Array(items) => {
                    for item in items {
                        out.push(item);
                    }
                }
                other => out.push(other),
            },
            "additionalItems"
            | "additionalProperties"
            | "not"
            | "if"
            | "then"
            | "else"
            | "contains"
            | "propertyNames" => {
                out.push(v);
            }
            _ => {}
        }
    }
}

/// Validates JSON schema `$ref` resolution hop depth (Item 5: prevents stack
/// overflow in `llguidance::define_ref`) and `pattern` / `patternProperties`
/// regex lengths (Item 14: prevents quadratic regex checks).
#[cfg(feature = "frontend")]
pub fn validate_schema_refs_and_patterns(
    root: &Value,
    max_ref_hops: usize,
    max_pattern_bytes: usize,
) -> Result<(), String> {
    // 1. Iterative walk over schema-valued positions checking pattern / patternProperties
    //    lengths and collecting all `$ref` targets.
    let mut stack: Vec<&Value> = vec![root];
    let mut ref_targets: Vec<&str> = Vec::new();
    let mut seen_start_refs: std::collections::HashSet<&str> = std::collections::HashSet::new();
    while let Some(node) = stack.pop() {
        let Value::Object(map) = node else {
            continue;
        };
        if let Some(Value::String(pat)) = map.get("pattern")
            && pat.len() > max_pattern_bytes
        {
            return Err(format!(
                "JSON schema pattern exceeds maximum length of {max_pattern_bytes} bytes"
            ));
        }
        if let Some(Value::Object(pp)) = map.get("patternProperties") {
            for key in pp.keys() {
                if key.len() > max_pattern_bytes {
                    return Err(format!(
                        "JSON schema patternProperties key exceeds maximum length of {max_pattern_bytes} bytes"
                    ));
                }
            }
        }
        if let Some(Value::String(target)) = map.get("$ref")
            && seen_start_refs.insert(target.as_str())
        {
            ref_targets.push(target.as_str());
        }
        push_schema_children(map, true, &mut stack);
    }

    // 2. Iteratively trace every local JSON-pointer `$ref` chain up to `max_ref_hops`.
    // Rejects deep linear chains (`$defs/a -> $defs/b -> ...`), property-named `"$defs"`
    // chains (`P1-S2-1`), unresolved/anchor refs, and percent-encoded bypasses while
    // allowing valid cyclic recursive schemas (`Node -> Node`).
    for start_ref in ref_targets {
        let mut work: Vec<(&str, Vec<usize>)> = vec![(start_ref, Vec::new())];
        let mut visited_edges: usize = 0;
        while let Some((ptr, path)) = work.pop() {
            visited_edges += 1;
            if visited_edges > 512 {
                return Err("JSON schema $ref graph exceeds complexity limit".into());
            }
            if ptr != "#" && !ptr.starts_with("#/") {
                return Err(format!(
                    "JSON schema $ref {ptr:?} must be a local JSON pointer starting with '#/' or '#'"
                ));
            }
            let Some(resolved) = resolve_local_json_pointer(root, ptr) else {
                return Err(format!(
                    "JSON schema $ref {ptr:?} does not resolve within this schema"
                ));
            };
            let target_addr = resolved as *const Value as usize;
            if path.contains(&target_addr) {
                // Valid recursive schema cycle (e.g. Tree -> children: [Tree]).
                continue;
            }
            let hops = path.len() + 1;
            if hops > max_ref_hops {
                return Err(format!(
                    "JSON schema $ref chain exceeds maximum depth of {max_ref_hops} hops"
                ));
            }
            let mut next_path = path;
            next_path.push(target_addr);

            // Collect unique outgoing `$ref`s reachable inside schema-valued children of
            // `resolved` (excluding nested `$defs`/`definitions` containers, while STILL
            // descending into user properties even if a property is named `"$defs"`).
            let mut sub_stack: Vec<&Value> = vec![resolved];
            let mut outgoing: std::collections::HashSet<&str> = std::collections::HashSet::new();
            while let Some(sub) = sub_stack.pop() {
                let Value::Object(map) = sub else {
                    continue;
                };
                if let Some(Value::String(next_ref)) = map.get("$ref")
                    && outgoing.insert(next_ref.as_str())
                {
                    work.push((next_ref.as_str(), next_path.clone()));
                }
                push_schema_children(map, false, &mut sub_stack);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "frontend")]
fn percent_decode_segment(raw: &str) -> Option<String> {
    if !raw.contains('%') {
        return Some(raw.to_owned());
    }
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(feature = "frontend")]
fn resolve_local_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let rest = pointer.strip_prefix('#')?;
    if rest.is_empty() {
        return Some(root);
    }
    let rest = rest.strip_prefix('/')?;
    let mut cur = root;
    for raw_seg in rest.split('/') {
        let decoded = percent_decode_segment(raw_seg)?;
        let seg = decoded.replace("~1", "/").replace("~0", "~");
        cur = match cur {
            Value::Object(map) => map.get(&seg)?,
            Value::Array(arr) => arr.get(seg.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cur)
}

/// Pre-validates PNG container structure before handing bytes to `png::Decoder`.
///
/// Closes Item 19 (`png 0.18.1` panic on short/malformed `PLTE` chunk with `EXPAND`)
/// and extracts header-only `(width, height)` without decoding pixels (Item 10).
pub fn validate_png_header_and_palette(bytes: &[u8]) -> Result<(u32, u32), String> {
    const SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 33 || &bytes[..8] != SIG {
        return Err("invalid PNG signature or truncated header".into());
    }
    let ihdr_len = u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if ihdr_len != 13 || &bytes[12..16] != b"IHDR" {
        return Err("invalid PNG IHDR chunk".into());
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
    let bit_depth = bytes[24];
    let color_type = bytes[25];
    if width == 0 || height == 0 {
        return Err("PNG has zero width or height".into());
    }

    // Walk top-level chunks checking bounds, PLTE validity, and tRNS bounds.
    let mut pos: usize = 8;
    let mut palette_entries: Option<usize> = None;
    let mut trns_len: Option<usize> = None;
    let mut chunk_count: usize = 0;
    while pos + 12 <= bytes.len() {
        chunk_count += 1;
        if chunk_count > 16_384 {
            return Err("PNG exceeds maximum chunk count".into());
        }
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(next_pos) = data_start.checked_add(len).and_then(|v| v.checked_add(4)) else {
            return Err("PNG chunk length overflow".into());
        };
        if next_pos > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        match ctype {
            b"PLTE" => {
                if len == 0 || len % 3 != 0 || len > 768 {
                    return Err("invalid PNG PLTE chunk length".into());
                }
                palette_entries = Some(len / 3);
            }
            b"tRNS" => {
                trns_len = Some(len);
            }
            b"acTL" => {
                return Err("animated PNG is not supported".into());
            }
            b"IEND" => break,
            _ => {}
        }
        pos = next_pos;
    }

    // Color type 3 (Indexed) requires a valid PLTE chunk with enough entries for bit_depth
    // (or at least valid palette entries; png 0.18.1 panics on short/empty PLTE under EXPAND).
    if color_type == 3 {
        let Some(entries) = palette_entries else {
            return Err("indexed PNG is missing PLTE chunk".into());
        };
        let max_entries = match bit_depth {
            1 => 2,
            2 => 4,
            4 => 16,
            8 => 256,
            _ => return Err("invalid indexed PNG bit depth".into()),
        };
        if entries == 0 || entries > max_entries {
            return Err("invalid indexed PNG palette size".into());
        }
        if let Some(tlen) = trns_len
            && tlen > entries
        {
            return Err("PNG tRNS chunk exceeds palette entry count".into());
        }
    }
    Ok((width, height))
}

/// Pre-validates WebP RIFF/VP8/VP8L/VP8X headers before `image_webp::WebPDecoder`
/// runs, blocking claimed-size allocations (N8) and huge Huffman-table bombs (Item 18).
pub fn validate_webp_header(bytes: &[u8], max_pixels: usize) -> Result<(u32, u32), String> {
    if bytes.len() < 20 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return Err("invalid WebP RIFF header".into());
    }
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    if riff_size < 12 || riff_size.saturating_add(8) > bytes.len() {
        return Err("WebP RIFF size exceeds actual payload length".into());
    }
    let end = riff_size + 8;
    let mut pos: usize = 12;
    let mut dims: Option<(u32, u32)> = None;
    let mut chunk_count: usize = 0;

    while pos + 8 <= end {
        chunk_count += 1;
        if chunk_count > 1024 {
            return Err("WebP exceeds maximum chunk count".into());
        }
        let fourcc = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(chunk_len) else {
            return Err("WebP chunk length overflow".into());
        };
        if data_end > end {
            return Err("WebP chunk size exceeds RIFF payload length".into());
        }
        let chunk = &bytes[data_start..data_end];
        match fourcc {
            b"VP8X" => {
                if chunk.len() < 10 {
                    return Err("truncated WebP VP8X chunk".into());
                }
                let flags = chunk[0];
                if (flags & 0x02) != 0 {
                    return Err("animated WebP is unsupported; provide a still image".into());
                }
                let w = 1 + (u32::from(chunk[4]) | (u32::from(chunk[5]) << 8) | (u32::from(chunk[6]) << 16));
                let h = 1 + (u32::from(chunk[7]) | (u32::from(chunk[8]) << 8) | (u32::from(chunk[9]) << 16));
                check_webp_dims(w, h, max_pixels)?;
                let canvas_pixels = (w as usize).saturating_mul(h as usize);
                if canvas_pixels > 4_194_304 && canvas_pixels > bytes.len().saturating_mul(32_768) {
                    return Err("WebP VP8X claimed canvas exceeds safe expansion ratio".into());
                }
                dims = Some((w, h));
            }
            b"ANIM" | b"ANMF" => {
                return Err("animated WebP is unsupported; provide a still image".into());
            }
            b"VP8 " => {
                if chunk.len() < 10 {
                    return Err("truncated WebP VP8 frame".into());
                }
                // Keyframe check (bit 0 == 0) and start code 0x9d 0x01 0x2a
                if (chunk[0] & 1) != 0 || chunk[3..6] != [0x9d, 0x01, 0x2a] {
                    return Err("invalid WebP VP8 keyframe header".into());
                }
                let w = u32::from(u16::from_le_bytes([chunk[6], chunk[7]]) & 0x3fff);
                let h = u32::from(u16::from_le_bytes([chunk[8], chunk[9]]) & 0x3fff);
                check_webp_dims(w, h, max_pixels)?;
                if let Some((cw, ch)) = dims
                    && (w > cw || h > ch)
                {
                    return Err("WebP VP8 frame exceeds declared VP8X canvas".into());
                }
                let pixels = (w as usize).saturating_mul(h as usize);
                if pixels > 4_194_304 && pixels > chunk.len().saturating_mul(32_768) {
                    return Err("WebP VP8 claimed dimensions exceed safe expansion ratio".into());
                }
                dims = Some(dims.unwrap_or((w, h)));
            }
            b"VP8L" => {
                if chunk.len() < 5 || chunk[0] != 0x2f {
                    return Err("invalid WebP VP8L header".into());
                }
                let bits = u32::from_le_bytes([chunk[1], chunk[2], chunk[3], chunk[4]]);
                let w = (bits & 0x3fff) + 1;
                let h = ((bits >> 14) & 0x3fff) + 1;
                let version = (bits >> 29) & 0x07;
                if version != 0 {
                    return Err("unsupported WebP VP8L version".into());
                }
                check_webp_dims(w, h, max_pixels)?;
                if let Some((cw, ch)) = dims
                    && (w > cw || h > ch)
                {
                    return Err("WebP VP8L frame exceeds declared VP8X canvas".into());
                }
                // Guard against tiny VP8L files claiming huge pixel dimensions (N8: 48-byte -> 384 MiB),
                // while permitting highly compressible valid solid-color lossless WebPs (e.g. 2048x2048).
                // Item 18 Huffman-table bombs are bounded directly inside `third_party/image-webp`.
                let pixels = (w as usize).saturating_mul(h as usize);
                if pixels > 4_194_304 && pixels > chunk.len().saturating_mul(32_768) {
                    return Err("WebP VP8L claimed dimensions exceed safe expansion ratio".into());
                }
                dims = Some(dims.unwrap_or((w, h)));
            }
            b"ALPH" => {
                if chunk.is_empty() {
                    return Err("empty WebP ALPH chunk".into());
                }
                let compression = chunk[0] & 0x03;
                if let Some((cw, ch)) = dims {
                    let pixels = (cw as usize).saturating_mul(ch as usize);
                    if compression == 0 && chunk.len().saturating_sub(1) != pixels {
                        return Err("uncompressed WebP ALPH chunk length mismatches canvas".into());
                    }
                    if compression == 1
                        && pixels > 4_194_304
                        && pixels > chunk.len().saturating_mul(32_768)
                    {
                        return Err("compressed WebP ALPH chunk exceeds safe expansion ratio".into());
                    }
                }
            }
            _ => {}
        }
        // RIFF chunks are padded to even byte offsets.
        let padded = chunk_len.saturating_add(chunk_len & 1);
        pos = match data_start.checked_add(padded) {
            Some(p) => p,
            None => return Err("WebP chunk offset overflow".into()),
        };
    }

    dims.ok_or_else(|| "WebP missing image frame dimensions".into())
}

fn check_webp_dims(w: u32, h: u32, max_pixels: usize) -> Result<(), String> {
    if w == 0 || h == 0 {
        return Err("WebP has zero width or height".into());
    }
    let pixels = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| "WebP dimensions overflow".to_owned())?;
    if pixels > max_pixels {
        return Err(format!(
            "WebP dimensions {w}x{h} ({pixels} pixels) exceed limit {max_pixels}"
        ));
    }
    Ok(())
}

/// Fast header-only dimension extractor for JPEG (`SOF0..SOF15`) without full decode.
pub fn peek_jpeg_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 4 || bytes[0] != 0xff || bytes[1] != 0xd8 {
        return Err("invalid JPEG SOI marker".into());
    }
    let mut pos = 2;
    let mut segments = 0;
    while pos + 4 <= bytes.len() {
        segments += 1;
        if segments > 4096 {
            return Err("JPEG exceeds maximum segment count".into());
        }
        while pos < bytes.len() && bytes[pos] != 0xff {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        if marker == 0x01 || (0xd0..=0xd7).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err("truncated JPEG segment".into());
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err("invalid JPEG segment length".into());
        }
        // SOF0..SOF15 excluding DHT (C4), JPG (C8), DAC (CC)
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            if seg_len < 7 {
                return Err("truncated JPEG SOF segment".into());
            }
            let h = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as u32;
            let w = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as u32;
            if w == 0 || h == 0 {
                return Err("JPEG has zero width or height".into());
            }
            return Ok((w, h));
        }
        pos += seg_len;
    }
    Err("JPEG missing SOF dimension header".into())
}

/// Fast header-only dimension extractor for GIF without full decode.
/// Inspects both the Logical Screen Descriptor and, if present, the first
/// Image Descriptor (`0x2C`, accounting for left/top offsets) to match `decode_gif`.
pub fn peek_gif_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return Err("invalid GIF header".into());
    }
    let mut w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
    let mut h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
    let packed = bytes[10];
    let mut pos: usize = 13;
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        pos = pos.saturating_add(gct_entries * 3);
    }
    let mut blocks = 0usize;
    while pos < bytes.len() && blocks < 256 {
        blocks += 1;
        match bytes[pos] {
            0x21 => {
                // Extension introducer: label + sub-blocks terminated by 0x00.
                pos = pos.saturating_add(2);
                let mut sub_blocks = 0usize;
                while pos < bytes.len() && sub_blocks < 4096 {
                    sub_blocks += 1;
                    let sz = bytes[pos] as usize;
                    pos += 1;
                    if sz == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sz);
                }
            }
            0x2c => {
                if pos + 10 <= bytes.len() {
                    let left = u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]) as u32;
                    let top = u16::from_le_bytes([bytes[pos + 3], bytes[pos + 4]]) as u32;
                    let iw = u16::from_le_bytes([bytes[pos + 5], bytes[pos + 6]]) as u32;
                    let ih = u16::from_le_bytes([bytes[pos + 7], bytes[pos + 8]]) as u32;
                    w = w.max(left.saturating_add(iw));
                    h = h.max(top.saturating_add(ih));
                }
                break;
            }
            0x3b => break,
            _ => break,
        }
    }
    if w == 0 || h == 0 {
        return Err("GIF has zero width or height".into());
    }
    Ok((w, h))
}

/// Splits text into byte ranges so that no single slice contains a contiguous
/// run of more than `max_run_chars` Unicode characters of the same class (Item 17).
///
/// On normal text (no single-class run > 65,536 chars), returns `None` so callers
/// take the untouched zero-copy fast path with bit-exact tokenization.
pub fn split_long_homogeneous_runs(
    text: &str,
    max_run_chars: usize,
) -> Option<Vec<std::ops::Range<usize>>> {
    if text.len() <= max_run_chars || max_run_chars < 64 {
        return None;
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Class {
        Letter,
        Space,
        Newline,
        Digit,
        Control,
        PunctOrSymbol,
    }
    let classify = |ch: char| -> Class {
        if ch.is_alphabetic() {
            Class::Letter
        } else if ch == '\n' || ch == '\r' {
            Class::Newline
        } else if ch.is_whitespace() {
            Class::Space
        } else if ch.is_numeric() {
            Class::Digit
        } else if ch.is_control() {
            Class::Control
        } else {
            Class::PunctOrSymbol
        }
    };

    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    let mut seg_start: usize = 0;
    let mut cur_class: Option<Class> = None;
    let mut run_len: usize = 0;

    for (byte_idx, ch) in text.char_indices() {
        let cls = classify(ch);
        if cur_class == Some(cls) {
            run_len += 1;
            if run_len >= max_run_chars {
                ranges.push(seg_start..byte_idx);
                seg_start = byte_idx;
                run_len = 1;
            }
        } else {
            cur_class = Some(cls);
            run_len = 1;
        }
    }
    if ranges.is_empty() {
        return None;
    }
    if seg_start < text.len() {
        ranges.push(seg_start..text.len());
    }
    Some(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "server")]
    #[test]
    fn reject_raw_value_marker_literal_and_unicode_escaped() {
        let literal = br#"{"n":{"$serde_json::private::RawValue":"2"}}"#;
        assert_eq!(
            validate_json_safety(literal, MAX_JSON_NESTING_DEPTH)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let escaped = br#"{"n":{"\u0024serde_json::private::RawValue":"2"}}"#;
        assert_eq!(
            validate_json_safety(escaped, MAX_JSON_NESTING_DEPTH)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let benign = br#"{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"hi"}]}"#;
        assert!(validate_json_safety(benign, MAX_JSON_NESTING_DEPTH).is_ok());
    }

    #[cfg(feature = "server")]
    #[test]
    fn reject_deep_json_nesting_before_serde() {
        let deep = format!("{}{}", "[".repeat(65), "]".repeat(65));
        assert_eq!(
            validate_json_safety(deep.as_bytes(), MAX_JSON_NESTING_DEPTH)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let ok = format!("{}{}", "[".repeat(64), "]".repeat(64));
        assert!(validate_json_safety(ok.as_bytes(), MAX_JSON_NESTING_DEPTH).is_ok());
    }

    #[cfg(feature = "server")]
    #[test]
    fn random_id_is_128_bit_hex_and_unique() {
        let a = random_id("resp-");
        let b = random_id("resp-");
        assert_eq!(a.len(), "resp-".len() + 32);
        assert_ne!(a, b);
    }

    #[cfg(feature = "server")]
    #[test]
    fn caller_owner_isolation_and_ephemeral_fail_closed() {
        let header_name = HeaderName::from_static("x-flare-owner");
        let mut h1 = HeaderMap::new();
        h1.insert(header_name.clone(), "alice".parse().unwrap());
        let mut h2 = HeaderMap::new();
        h2.insert(header_name.clone(), "bob".parse().unwrap());
        let empty = HeaderMap::new();

        let alice_a = CallerOwner::from_headers(&h1, Some(&header_name));
        let alice_b = CallerOwner::from_headers(&h1, Some(&header_name));
        let bob = CallerOwner::from_headers(&h2, Some(&header_name));
        let anon_a = CallerOwner::from_headers(&empty, Some(&header_name));
        let anon_b = CallerOwner::from_headers(&empty, Some(&header_name));

        assert!(alice_a.owns(&alice_b));
        assert!(!alice_a.owns(&bob));
        assert!(!bob.owns(&alice_a));
        assert!(!anon_a.owns(&anon_b));
        assert!(!anon_a.owns(&anon_a));
        assert_ne!(alice_a.cache_salt_bytes(), bob.cache_salt_bytes());
        assert_ne!(anon_a.cache_salt_bytes(), anon_b.cache_salt_bytes());
    }

    #[cfg(feature = "frontend")]
    #[test]
    fn reject_deep_ref_chain_and_long_pattern() {
        // 50-hop linear $defs ref chain (Item 5 reproducer)
        let mut defs = serde_json::Map::new();
        for i in 0..50 {
            let next = if i + 1 < 50 {
                serde_json::json!({ "$ref": format!("#/$defs/n{}", i + 1) })
            } else {
                serde_json::json!({ "type": "string" })
            };
            defs.insert(format!("n{i}"), next);
        }
        let schema = serde_json::json!({
            "$ref": "#/$defs/n0",
            "$defs": defs
        });
        assert!(validate_schema_refs_and_patterns(&schema, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_err());

        // Long regex pattern (Item 14 reproducer)
        let long_pat = serde_json::json!({
            "type": "string",
            "pattern": "a".repeat(MAX_SCHEMA_PATTERN_BYTES + 1)
        });
        assert!(validate_schema_refs_and_patterns(&long_pat, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_err());

        // P1-3: Percent-encoded linear chain (> MAX_SCHEMA_REF_HOPS) must ALSO be caught.
        let mut pct_defs = serde_json::Map::new();
        for i in 0..40 {
            let next = if i + 1 < 40 {
                let encoded_idx: String = format!("{}", i + 1)
                    .bytes()
                    .map(|b| format!("%{b:02X}"))
                    .collect();
                serde_json::json!({ "$ref": format!("#/$defs/n{encoded_idx}") })
            } else {
                serde_json::json!({ "type": "string" })
            };
            pct_defs.insert(format!("n{i}"), next);
        }
        let pct_schema = serde_json::json!({
            "$ref": "#/$defs/n%30",
            "$defs": pct_defs
        });
        assert!(validate_schema_refs_and_patterns(&pct_schema, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_err());

        // P1-3: Valid cyclic recursive schema (Node -> children: [Node]) must PASS.
        let recursive = serde_json::json!({
            "$ref": "#/$defs/Node",
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "children": { "type": "array", "items": { "$ref": "#/$defs/Node" } }
                    }
                }
            }
        });
        assert!(validate_schema_refs_and_patterns(&recursive, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_ok());

        // P1-3: Anchor or unresolved $ref must fail closed.
        let anchor = serde_json::json!({ "$ref": "#my_anchor" });
        assert!(validate_schema_refs_and_patterns(&anchor, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_err());

        // P1-S2-1: Linear $ref chain smuggled inside a user property literally named "$defs" must be caught!
        let mut prop_defs = serde_json::Map::new();
        for i in 0..40 {
            let next = if i + 1 < 40 {
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "$defs": { "$ref": format!("#/$defs/n{}", i + 1) }
                    }
                })
            } else {
                serde_json::json!({ "type": "string" })
            };
            prop_defs.insert(format!("n{i}"), next);
        }
        let prop_schema = serde_json::json!({
            "$ref": "#/$defs/n0",
            "$defs": prop_defs
        });
        assert!(validate_schema_refs_and_patterns(&prop_schema, MAX_SCHEMA_REF_HOPS, MAX_SCHEMA_PATTERN_BYTES).is_err());
    }

    #[cfg(feature = "server")]
    #[test]
    fn deadline_slice_reader_enforces_timeout_on_empty_deflate_blocks() {
        // 512 KiB of zero-output deflate stream read with zero deadline must fail with 408 immediately.
        let payload = vec![0u8; 512 * 1024];
        let bounded = DeadlineSliceReader::new(&payload, std::time::Duration::ZERO);
        let decoder = flate2::read::ZlibDecoder::new(bounded);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let err = read_decompressed_bounded(decoder, 1024 * 1024, std::time::Duration::ZERO)
            .expect_err("zero-deadline reader must time out");
        assert_eq!(err.0, StatusCode::REQUEST_TIMEOUT);
    }

    #[test]
    fn reject_short_png_palette_and_claimed_size_webp() {
        // Indexed PNG (color_type=3, bit_depth=8) with invalid 2-byte PLTE (not % 3 == 0)
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&1u32.to_be_bytes()); // w=1
        png.extend_from_slice(&1u32.to_be_bytes()); // h=1
        png.extend_from_slice(&[8, 3, 0, 0, 0]); // bit_depth=8, color_type=3
        png.extend_from_slice(&[0; 4]); // CRC placeholder
        png.extend_from_slice(&2u32.to_be_bytes()); // bad PLTE length=2
        png.extend_from_slice(b"PLTE");
        png.extend_from_slice(&[1, 2]);
        png.extend_from_slice(&[0; 4]);
        assert!(validate_png_header_and_palette(&png).is_err());

        // 48-byte WebP claiming huge RIFF/VP8L size (N8 reproducer)
        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&(1024u32 * 1024u32).to_le_bytes()); // lies about RIFF size
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"VP8L");
        webp.extend_from_slice(&100u32.to_le_bytes());
        webp.extend_from_slice(&[0u8; 28]);
        assert!(validate_webp_header(&webp, 16_777_216).is_err());

        // 36-byte lossy VP8 claiming 4096x4096 (N8 lossy claimed-size reproducer)
        let mut vp8_bomb = Vec::new();
        vp8_bomb.extend_from_slice(b"RIFF");
        vp8_bomb.extend_from_slice(&(28u32).to_le_bytes());
        vp8_bomb.extend_from_slice(b"WEBP");
        vp8_bomb.extend_from_slice(b"VP8 ");
        vp8_bomb.extend_from_slice(&(16u32).to_le_bytes());
        vp8_bomb.extend_from_slice(&[0x00, 0x00, 0x00, 0x9d, 0x01, 0x2a]);
        vp8_bomb.extend_from_slice(&4096u16.to_le_bytes());
        vp8_bomb.extend_from_slice(&4096u16.to_le_bytes());
        vp8_bomb.extend_from_slice(&[0u8; 6]);
        assert!(validate_webp_header(&vp8_bomb, 33_554_432).is_err());

        // P1-2: Valid solid-color 1024x1024 lossless WebP (small compressed chunk) must NOT be falsely rejected!
        let mut valid_vp8l = Vec::new();
        valid_vp8l.extend_from_slice(b"RIFF");
        valid_vp8l.extend_from_slice(&(20 + 256u32).to_le_bytes());
        valid_vp8l.extend_from_slice(b"WEBP");
        valid_vp8l.extend_from_slice(b"VP8L");
        valid_vp8l.extend_from_slice(&(264u32).to_le_bytes());
        valid_vp8l.push(0x2f);
        let bits = (1023u32) | (1023u32 << 14); // 1024x1024, version 0
        valid_vp8l.extend_from_slice(&bits.to_le_bytes());
        valid_vp8l.resize(28 + 256, 0u8);
        assert_eq!(validate_webp_header(&valid_vp8l, 33_554_432).unwrap(), (1024, 1024));
    }

    #[test]
    fn split_long_homogeneous_runs_splits_only_pathological_runs() {
        assert!(split_long_homogeneous_runs("normal hello world prompt", 4096).is_none());
        let bomb = "a".repeat(10_000);
        let ranges = split_long_homogeneous_runs(&bomb, 4096).unwrap();
        assert!(ranges.len() >= 3);
        let rejoined: String = ranges.iter().map(|r| &bomb[r.clone()]).collect();
        assert_eq!(rejoined, bomb);
        // P1-6: Unicode Cyrillic letters & repeated punctuation also split safely on char boundaries.
        let unicode_bomb = "я".repeat(5_000);
        let u_ranges = split_long_homogeneous_runs(&unicode_bomb, 1024).unwrap();
        let u_rejoined: String = u_ranges.iter().map(|r| &unicode_bomb[r.clone()]).collect();
        assert_eq!(u_rejoined, unicode_bomb);
    }

    #[cfg(feature = "server")]
    #[test]
    fn caller_owner_from_signed_subject_isolates_subjects_and_headers() {
        let alice1 = CallerOwner::from_signed_subject(b"tenant-alice");
        let alice2 = CallerOwner::from_signed_subject(b"tenant-alice");
        let bob = CallerOwner::from_signed_subject(b"tenant-bob");
        assert!(alice1.owns(&alice2));
        assert!(!alice1.owns(&bob));
        assert_eq!(alice1.cache_salt_bytes(), alice2.cache_salt_bytes());
        assert_ne!(alice1.cache_salt_bytes(), bob.cache_salt_bytes());

        // Fixed-width 16-byte QoS Scope::subject slices work identically.
        let sub_a = CallerOwner::from_signed_subject(&[0x11u8; 16]);
        let sub_a2 = CallerOwner::from_signed_subject(&[0x11u8; 16]);
        let sub_b = CallerOwner::from_signed_subject(&[0x22u8; 16]);
        assert!(sub_a.owns(&sub_a2));
        assert!(!sub_a.owns(&sub_b));

        // Domain separation: an unsigned --owner-header with the same value never collides.
        let mut headers = HeaderMap::new();
        let header_name = HeaderName::from_static("x-flare-owner");
        headers.insert(header_name.clone(), "tenant-alice".parse().unwrap());
        let from_header = CallerOwner::from_headers(&headers, Some(&header_name));
        assert!(!alice1.owns(&from_header));
        assert_ne!(alice1.cache_salt_bytes(), from_header.cache_salt_bytes());

        // Empty subject fails closed to Ephemeral and never shares ownership or cache salt.
        let empty1 = CallerOwner::from_signed_subject(b"");
        let empty2 = CallerOwner::from_signed_subject(b"");
        assert!(!empty1.owns(&empty2));
        assert!(empty1.cache_salt_bytes().is_some());
        assert_ne!(empty1.cache_salt_bytes(), empty2.cache_salt_bytes());
    }
}
