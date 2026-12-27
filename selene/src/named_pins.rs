/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Durable, crash-safe named checkpoint pins stored under the disk prefix cache root.
//!
//! Each manifest lives at `<prefix_cache_disk>/named_pins/<id>.json` and binds an
//! opaque caller identifier to a committed [`PrefixKey`] and its full ancestor chain.
//! Manifests are written to a hidden temporary file, fsynced, atomically renamed, and
//! followed by a parent directory fsync strictly after the referenced record files
//! are durable on disk. On startup, [`DiskStore`](crate::disk_store::DiskStore) scans
//! these manifests and re-pins every complete chain before eviction or serving begins.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;

use crate::{Error, PrefixKey, Result, geometry::invalid};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Error from persisting a named pin manifest, recording whether `rename` already
/// exposed the new file on disk (so callers retain pins on post-rename sync errors).
#[derive(Debug)]
pub struct ManifestWriteError {
    pub error: Error,
    pub renamed: bool,
}

/// Subdirectory inside `--prefix-cache-disk` holding named checkpoint pin manifests.
pub const NAMED_PINS_SUBDIR: &str = "named_pins";
/// Current on-disk manifest schema version.
pub const NAMED_PIN_SCHEMA_VERSION: u32 = 1;
/// Maximum serialized caller metadata payload retained in one pin manifest (64 KiB).
pub const MAX_METADATA_JSON_BYTES: usize = 64 * 1024;
/// Maximum allowed length of a caller-supplied pin identifier.
pub const MAX_PIN_ID_LEN: usize = 128;

/// Durable manifest pinning one committed disk checkpoint and its full ancestor chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedCheckpointPin {
    pub version: u32,
    pub id: String,
    pub key: PrefixKey,
    /// Full ancestor chain from nearest parent up to the root record.
    pub ancestors: Vec<PrefixKey>,
    pub created_unix_ms: u64,
    /// Optional opaque JSON metadata supplied by the caller.
    pub metadata_json: Option<String>,
}

/// Immediate outcome of requesting a durable named pin on a disk store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NamedPinStatus {
    /// Record and full ancestor chain are durable on disk, fsynced, pinned, and
    /// the manifest has been atomically renamed into `named_pins/`.
    Pinned(NamedCheckpointPin),
    /// Record is currently in flight outbound; the manifest will be fsynced and
    /// atomically renamed strictly after `TransportEvent::Stored` succeeds.
    Pending,
}

/// Validate an opaque caller-supplied named checkpoint pin identifier.
pub fn validate_pin_id(id: &str) -> Result<()> {
    if id.is_empty()
        || id.len() > MAX_PIN_ID_LEN
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(invalid(format!("invalid named checkpoint pin ID {id:?}")));
    }
    Ok(())
}

/// Validate optional caller-supplied metadata string size.
pub fn validate_metadata_json(metadata_json: Option<&str>) -> Result<()> {
    if let Some(meta) = metadata_json
        && meta.len() > MAX_METADATA_JSON_BYTES
    {
        return Err(invalid(format!(
            "named checkpoint metadata ({} bytes) exceeds limit ({MAX_METADATA_JSON_BYTES} bytes)",
            meta.len()
        )));
    }
    Ok(())
}

/// Return the `named_pins` directory path beneath `base_dir`.
pub fn pins_dir(base_dir: &Path) -> PathBuf {
    base_dir.join(NAMED_PINS_SUBDIR)
}

/// Return the final manifest path for `id` beneath `base_dir`.
pub fn pin_manifest_path(base_dir: &Path, id: &str) -> PathBuf {
    pins_dir(base_dir).join(format!("{id}.json"))
}

pub(crate) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u128::from(u64::MAX)) as u64
}

fn ensure_not_symlink(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(invalid(format!(
            "refusing symlink path {} in named checkpoint pins",
            path.display()
        ))),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(Error::caused_by(
            format!("inspect named checkpoint path {}", path.display()),
            err,
        )),
    }
}

fn open_readonly_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW);
    opts.open(path)
}

fn ensure_pins_dir(base_dir: &Path) -> Result<PathBuf> {
    ensure_not_symlink(base_dir)?;
    let dir = pins_dir(base_dir);
    ensure_not_symlink(&dir)?;
    let existed = dir.exists();
    fs::create_dir_all(&dir).map_err(|err| {
        Error::caused_by(
            format!("create named checkpoint directory {}", dir.display()),
            err,
        )
    })?;
    ensure_not_symlink(&dir)?;
    let meta = fs::symlink_metadata(&dir).map_err(|err| {
        Error::caused_by(
            format!("inspect named checkpoint directory {}", dir.display()),
            err,
        )
    })?;
    if !meta.is_dir() {
        return Err(invalid(format!(
            "named checkpoint path {} is not a directory",
            dir.display()
        )));
    }
    if !existed {
        // Persist the new `named_pins` directory entry in its parent directory.
        sync_dir(base_dir)?;
    }
    Ok(dir)
}

#[cfg(unix)]
pub fn sync_dir_durable(dir: &Path) -> Result<()> {
    let handle = open_readonly_nofollow(dir).map_err(|err| {
        Error::caused_by(
            format!("open named checkpoint directory {} for sync", dir.display()),
            err,
        )
    })?;
    handle.sync_all().map_err(|err| {
        Error::caused_by(
            format!("sync named checkpoint directory {}", dir.display()),
            err,
        )
    })
}

#[cfg(not(unix))]
pub fn sync_dir_durable(_dir: &Path) -> Result<()> {
    Ok(())
}

fn sync_dir(dir: &Path) -> Result<()> {
    sync_dir_durable(dir)
}

/// Fsync one committed file on disk (with `O_NOFOLLOW`) prior to publishing its pin manifest.
pub fn sync_file_durable(path: &Path) -> Result<()> {
    let file = open_readonly_nofollow(path).map_err(|err| {
        Error::caused_by(
            format!("open checkpoint record {} for sync", path.display()),
            err,
        )
    })?;
    let meta = file.metadata().map_err(|err| {
        Error::caused_by(
            format!("inspect checkpoint record {} for sync", path.display()),
            err,
        )
    })?;
    if !meta.is_file() {
        return Err(invalid(format!(
            "checkpoint record path {} is not a regular file",
            path.display()
        )));
    }
    file.sync_all().map_err(|err| {
        Error::caused_by(
            format!("sync checkpoint record {}", path.display()),
            err,
        )
    })
}

/// Atomically persist a pin manifest using an exclusively created unique temp file,
/// `O_NOFOLLOW`, `fsync`, atomic `rename`, and directory `fsync`.
pub fn write_pin_manifest_checked(
    base_dir: &Path,
    pin: &NamedCheckpointPin,
) -> std::result::Result<PathBuf, ManifestWriteError> {
    let pre = |error: Error| ManifestWriteError {
        error,
        renamed: false,
    };
    validate_pin_id(&pin.id).map_err(pre)?;
    validate_metadata_json(pin.metadata_json.as_deref()).map_err(pre)?;
    if pin.version != NAMED_PIN_SCHEMA_VERSION {
        return Err(pre(invalid(format!(
            "unsupported named checkpoint manifest version {}",
            pin.version
        ))));
    }
    let dir = ensure_pins_dir(base_dir).map_err(pre)?;
    let encoded = encode_pin_json(pin);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(".{}.{}.{:x}.json.tmp", pin.id, std::process::id(), seq));
    let final_path = dir.join(format!("{}.json", pin.id));
    ensure_not_symlink(&final_path).map_err(pre)?;

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    opts.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    let mut file = opts.open(&tmp_path).map_err(|err| {
        pre(Error::caused_by(
            format!("create temp named checkpoint manifest {}", tmp_path.display()),
            err,
        ))
    })?;
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(encoded.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &final_path)?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(pre(Error::caused_by(
            format!("write named checkpoint manifest {}", final_path.display()),
            err,
        )));
    }
    if let Err(error) = sync_dir(&dir) {
        // Rename succeeded, so the manifest is already visible on disk.
        return Err(ManifestWriteError {
            error,
            renamed: true,
        });
    }
    Ok(final_path)
}

/// Atomically persist a pin manifest (`tmp` + `fsync` + `rename` + dir `fsync`).
pub fn write_pin_manifest(base_dir: &Path, pin: &NamedCheckpointPin) -> Result<PathBuf> {
    write_pin_manifest_checked(base_dir, pin).map_err(|e| e.error)
}

/// Remove a pin manifest and fsync the parent directory. Returns `true` if a file was removed.
pub fn remove_pin_manifest(base_dir: &Path, id: &str) -> Result<bool> {
    validate_pin_id(id)?;
    let dir = pins_dir(base_dir);
    ensure_not_symlink(&dir)?;
    if !dir.exists() {
        return Ok(false);
    }
    let final_path = dir.join(format!("{id}.json"));
    ensure_not_symlink(&final_path)?;
    let removed = match fs::remove_file(&final_path) {
        Ok(()) => true,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => {
            return Err(Error::caused_by(
                format!("remove named checkpoint manifest {}", final_path.display()),
                err,
            ));
        }
    };
    if removed {
        sync_dir(&dir)?;
    }
    Ok(removed)
}

/// Scan `named_pins/` under `base_dir`, remove stray `.*.tmp` files, and parse all `*.json` manifests.
pub fn scan_pin_manifests(base_dir: &Path) -> Result<Vec<NamedCheckpointPin>> {
    let dir = pins_dir(base_dir);
    ensure_not_symlink(&dir)?;
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let meta = fs::symlink_metadata(&dir).map_err(|err| {
        Error::caused_by(
            format!("inspect named checkpoint directory {}", dir.display()),
            err,
        )
    })?;
    if !meta.is_dir() {
        return Err(invalid(format!(
            "named checkpoint path {} is not a directory",
            dir.display()
        )));
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(&dir).map_err(|err| {
        Error::caused_by(
            format!("read named checkpoint directory {}", dir.display()),
            err,
        )
    })? {
        let entry = entry.map_err(|err| {
            Error::caused_by(
                format!("read entry in named checkpoint directory {}", dir.display()),
                err,
            )
        })?;
        entries.push(entry.path());
    }
    entries.sort();

    let mut pins = Vec::new();
    for path in entries {
        let meta = fs::symlink_metadata(&path).map_err(|err| {
            Error::caused_by(
                format!("inspect named checkpoint entry {}", path.display()),
                err,
            )
        })?;
        if meta.file_type().is_symlink() {
            return Err(invalid(format!(
                "refusing symlink entry {} in named checkpoint directory",
                path.display()
            )));
        }
        if !meta.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.starts_with('.') && file_name.ends_with(".tmp") {
            let _ = fs::remove_file(&path);
            continue;
        }
        let Some(stem) = file_name.strip_suffix(".json") else {
            continue;
        };
        let raw = {
            use std::io::Read as _;
            let mut file = open_readonly_nofollow(&path).map_err(|err| {
                Error::caused_by(
                    format!("open named checkpoint manifest {}", path.display()),
                    err,
                )
            })?;
            let file_meta = file.metadata().map_err(|err| {
                Error::caused_by(
                    format!("inspect named checkpoint manifest {}", path.display()),
                    err,
                )
            })?;
            if !file_meta.is_file() {
                continue;
            }
            let mut buf = String::new();
            file.read_to_string(&mut buf).map_err(|err| {
                Error::caused_by(
                    format!("read named checkpoint manifest {}", path.display()),
                    err,
                )
            })?;
            buf
        };
        let pin = decode_pin_json(&raw).map_err(|err| {
            invalid(format!(
                "invalid named checkpoint manifest {}: {err}",
                path.display()
            ))
        })?;
        if pin.id != stem {
            return Err(invalid(format!(
                "named checkpoint manifest {} contains mismatched id {:?}",
                path.display(),
                pin.id
            )));
        }
        pins.push(pin);
    }
    Ok(pins)
}

fn push_hex(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

fn parse_hex_16(s: &str) -> Result<[u8; 16]> {
    if s.len() != 32 {
        return Err(invalid("prefix key digest must be 32 hex characters"));
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 16];
    let nibble = |b: u8| -> Result<u8> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(invalid("prefix key digest contains non-hex character")),
        }
    };
    for i in 0..16 {
        out[i] = (nibble(bytes[i * 2])? << 4) | nibble(bytes[i * 2 + 1])?;
    }
    Ok(out)
}

fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_prefix_key_json(out: &mut String, key: &PrefixKey) {
    use std::fmt::Write as _;
    out.push_str("{\"consumed_tokens\":");
    let _ = write!(out, "{}", key.consumed_tokens);
    out.push_str(",\"digest\":\"");
    push_hex(out, &key.digest);
    out.push_str("\"}");
}

/// Serialize a [`NamedCheckpointPin`] into canonical UTF-8 JSON without external crates.
pub fn encode_pin_json(pin: &NamedCheckpointPin) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(256);
    out.push_str("{\"version\":");
    let _ = write!(out, "{}", pin.version);
    out.push_str(",\"id\":");
    push_json_string(&mut out, &pin.id);
    out.push_str(",\"key\":");
    push_prefix_key_json(&mut out, &pin.key);
    out.push_str(",\"ancestors\":[");
    for (i, anc) in pin.ancestors.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_prefix_key_json(&mut out, anc);
    }
    out.push_str("],\"created_unix_ms\":");
    let _ = write!(out, "{}", pin.created_unix_ms);
    out.push_str(",\"metadata_json\":");
    match &pin.metadata_json {
        Some(meta) => push_json_string(&mut out, meta),
        None => out.push_str("null"),
    }
    out.push('}');
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            _ => Err(invalid(format!(
                "expected byte {:?} at offset {}",
                expected as char, self.pos
            ))),
        }
    }

    fn parse_u64(&mut self) -> Result<u64> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(invalid(format!("expected unsigned integer at offset {start}")));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| invalid("invalid utf8 integer"))?;
        s.parse::<u64>()
            .map_err(|_| invalid("unsigned integer overflow"))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(invalid("truncated unicode escape"));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| invalid("invalid unicode escape"))?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| invalid("invalid hex in unicode escape"))
    }

    fn parse_string(&mut self) -> Result<String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(invalid("truncated JSON escape"));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&first) {
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(invalid("missing low surrogate in JSON string"));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(invalid("invalid low surrogate in JSON string"));
                                }
                                let code = 0x10000
                                    + (((first as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(code)
                                    .ok_or_else(|| invalid("invalid surrogate code point"))?
                            } else {
                                char::from_u32(first as u32)
                                    .ok_or_else(|| invalid("invalid unicode scalar value"))?
                            };
                            out.push(ch);
                        }
                        _ => return Err(invalid("unsupported JSON escape sequence")),
                    }
                }
                c if c < 0x20 => return Err(invalid("unescaped control character in JSON string")),
                c if c < 0x80 => out.push(c as char),
                _ => {
                    let start = self.pos - 1;
                    let width = match b {
                        0xC0..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF7 => 4,
                        _ => return Err(invalid("invalid UTF-8 lead byte in JSON string")),
                    };
                    let end = start + width;
                    if end > self.bytes.len() {
                        return Err(invalid("truncated UTF-8 sequence in JSON string"));
                    }
                    let slice = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| invalid("invalid UTF-8 sequence in JSON string"))?;
                    out.push_str(slice);
                    self.pos = end;
                }
            }
        }
        Err(invalid("unterminated JSON string"))
    }

    fn parse_nullable_string(&mut self) -> Result<Option<String>> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            return Ok(None);
        }
        self.parse_string().map(Some)
    }

    fn parse_prefix_key(&mut self) -> Result<PrefixKey> {
        self.expect_byte(b'{')?;
        let mut consumed_tokens = None;
        let mut digest = None;
        if self.peek() == Some(b'}') {
            return Err(invalid("empty prefix key object"));
        }
        loop {
            let field = self.parse_string()?;
            self.expect_byte(b':')?;
            match field.as_str() {
                "consumed_tokens" => {
                    if consumed_tokens.replace(self.parse_u64()?).is_some() {
                        return Err(invalid("duplicate consumed_tokens field"));
                    }
                }
                "digest" => {
                    let hex = self.parse_string()?;
                    if digest.replace(parse_hex_16(&hex)?).is_some() {
                        return Err(invalid("duplicate digest field"));
                    }
                }
                other => return Err(invalid(format!("unknown prefix key field {other:?}"))),
            }
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(invalid("expected ',' or '}' in prefix key object")),
            }
        }
        Ok(PrefixKey {
            consumed_tokens: consumed_tokens
                .ok_or_else(|| invalid("missing consumed_tokens field"))?,
            digest: digest.ok_or_else(|| invalid("missing digest field"))?,
        })
    }

    fn parse_prefix_key_array(&mut self) -> Result<Vec<PrefixKey>> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_prefix_key()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(invalid("expected ',' or ']' in ancestors array")),
            }
        }
        Ok(out)
    }
}

/// Parse and strictly validate a [`NamedCheckpointPin`] JSON manifest.
pub fn decode_pin_json(raw: &str) -> Result<NamedCheckpointPin> {
    let mut parser = JsonParser::new(raw);
    parser.expect_byte(b'{')?;
    let mut version = None;
    let mut id = None;
    let mut key = None;
    let mut ancestors = None;
    let mut created_unix_ms = None;
    let mut metadata_json = None;
    let mut seen_metadata = false;

    if parser.peek() == Some(b'}') {
        return Err(invalid("empty named checkpoint manifest"));
    }
    loop {
        let field = parser.parse_string()?;
        parser.expect_byte(b':')?;
        match field.as_str() {
            "version" => {
                let v = u32::try_from(parser.parse_u64()?)
                    .map_err(|_| invalid("manifest version overflow"))?;
                if version.replace(v).is_some() {
                    return Err(invalid("duplicate version field"));
                }
            }
            "id" => {
                if id.replace(parser.parse_string()?).is_some() {
                    return Err(invalid("duplicate id field"));
                }
            }
            "key" => {
                if key.replace(parser.parse_prefix_key()?).is_some() {
                    return Err(invalid("duplicate key field"));
                }
            }
            "ancestors" => {
                if ancestors.replace(parser.parse_prefix_key_array()?).is_some() {
                    return Err(invalid("duplicate ancestors field"));
                }
            }
            "created_unix_ms" => {
                if created_unix_ms.replace(parser.parse_u64()?).is_some() {
                    return Err(invalid("duplicate created_unix_ms field"));
                }
            }
            "metadata_json" => {
                if seen_metadata {
                    return Err(invalid("duplicate metadata_json field"));
                }
                seen_metadata = true;
                metadata_json = parser.parse_nullable_string()?;
            }
            other => return Err(invalid(format!("unknown manifest field {other:?}"))),
        }
        match parser.peek() {
            Some(b',') => {
                parser.pos += 1;
            }
            Some(b'}') => {
                parser.pos += 1;
                break;
            }
            _ => return Err(invalid("expected ',' or '}' in manifest object")),
        }
    }
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(invalid("trailing bytes in named checkpoint manifest"));
    }
    let version = version.ok_or_else(|| invalid("missing version field"))?;
    if version != NAMED_PIN_SCHEMA_VERSION {
        return Err(invalid(format!(
            "unsupported named checkpoint manifest version {version}"
        )));
    }
    let id = id.ok_or_else(|| invalid("missing id field"))?;
    validate_pin_id(&id)?;
    validate_metadata_json(metadata_json.as_deref())?;
    Ok(NamedCheckpointPin {
        version,
        id,
        key: key.ok_or_else(|| invalid("missing key field"))?,
        ancestors: ancestors.ok_or_else(|| invalid("missing ancestors field"))?,
        created_unix_ms: created_unix_ms
            .ok_or_else(|| invalid("missing created_unix_ms field"))?,
        metadata_json,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "flare-selene-named-pins-{tag}-{}-{}",
            std::process::id(),
            now_unix_ms()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn named_pin_json_roundtrip_and_id_validation() {
        for bad in ["", "../escape", "a/b", "a\\b", "bad id", &"x".repeat(MAX_PIN_ID_LEN + 1)] {
            assert!(validate_pin_id(bad).is_err(), "expected rejection for {bad:?}");
        }
        assert!(validate_pin_id("anchor_v1-prod").is_ok());

        let pin = NamedCheckpointPin {
            version: NAMED_PIN_SCHEMA_VERSION,
            id: "anchor-1".into(),
            key: PrefixKey {
                consumed_tokens: 4096,
                digest: [0xab; 16],
            },
            ancestors: vec![
                PrefixKey {
                    consumed_tokens: 2048,
                    digest: [0x12; 16],
                },
                PrefixKey {
                    consumed_tokens: 1024,
                    digest: [0x01; 16],
                },
            ],
            created_unix_ms: 1_760_000_000_123,
            metadata_json: Some("{\"note\":\"line1\\n\\\"quoted\\\" 東京 🚀\"}".into()),
        };
        let encoded = encode_pin_json(&pin);
        let decoded = decode_pin_json(&encoded).unwrap();
        assert_eq!(decoded, pin);

        let dir = temp_dir("roundtrip");
        let stray_tmp = pins_dir(&dir);
        fs::create_dir_all(&stray_tmp).unwrap();
        fs::write(stray_tmp.join(".stale.json.tmp"), b"partial").unwrap();

        let path = write_pin_manifest(&dir, &pin).unwrap();
        assert!(path.exists());
        let scanned = scan_pin_manifests(&dir).unwrap();
        assert_eq!(scanned, vec![pin.clone()]);
        assert!(!stray_tmp.join(".stale.json.tmp").exists());
        assert!(remove_pin_manifest(&dir, "anchor-1").unwrap());
        assert!(!remove_pin_manifest(&dir, "anchor-1").unwrap());
        assert!(scan_pin_manifests(&dir).unwrap().is_empty());

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn decode_rejects_bad_version_and_mismatched_digest() {
        let bad_ver = r#"{"version":2,"id":"a","key":{"consumed_tokens":64,"digest":"00000000000000000000000000000000"},"ancestors":[],"created_unix_ms":1,"metadata_json":null}"#;
        assert!(decode_pin_json(bad_ver).is_err());

        let bad_hex = r#"{"version":1,"id":"a","key":{"consumed_tokens":64,"digest":"zzzz"},"ancestors":[],"created_unix_ms":1,"metadata_json":null}"#;
        assert!(decode_pin_json(bad_hex).is_err());

        let bad_trailing = r#"{"version":1,"id":"a","key":{"consumed_tokens":64,"digest":"00000000000000000000000000000000"},"ancestors":[],"created_unix_ms":1,"metadata_json":null} x"#;
        assert!(decode_pin_json(bad_trailing).is_err());
    }
}
