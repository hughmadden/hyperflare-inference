/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Ed25519 verification, strict JSON validation, and bounded replay protection
//! for signed `POST /v1/chat/completions` Inference QoS v1 grants.

// Consumed by Commit 2d.3 (managed QoS HTTP/CLI wiring).
#![allow(dead_code)]

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap},
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use ring::{
    digest::{SHA256, digest},
    rand::{SecureRandom, SystemRandom},
    signature::{ED25519, UnparsedPublicKey},
};
use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::value::RawValue;

use super::{Grant, Lane, Scope, Window};
use crate::{AdmissionError, Error, ExecutionError, Result};

/// Maximum byte length accepted for a signed QoS verifier configuration file.
pub(crate) const MAX_VERIFIER_CONFIG_BYTES: usize = 64 * 1024;
/// Maximum byte length accepted for the `X-Inference-QoS` header value.
pub(crate) const MAX_HEADER_BYTES: usize = 4 * 1024;
/// Maximum byte length accepted for a signed `POST /v1/chat/completions` body.
pub(crate) const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
/// Maximum number of live unexpired nonces retained per listener audience.
pub(crate) const MAX_REPLAY_ENTRIES: usize = 65_536;

const CONFIG_VERSION: u64 = 1;
const GRANT_VERSION: u64 = 1;
const MAX_VIP_SLOTS: u64 = u16::MAX as u64;
const MAX_EXP_WINDOW_SECS: u64 = 60;
const MAX_REVISION: u64 = (1u64 << 53) - 1;
const MAX_BATCH_WAIT_SECS: u64 = 86_400;
const MAX_CONCURRENT: u64 = u16::MAX as u64;
const MAX_TPS: u64 = 1_000_000;
// Rolling 5h window allows one second of ceiling rounding carry relative to floored iat.
const MAX_ROLLING_WINDOW_SECS: u64 = 18_001;
// Calendar month cutoff allows up to 31 days without rounding carry.
const MAX_MONTHLY_WINDOW_SECS: u64 = 31 * 86_400;
const SIGNING_PREFIX: &[u8] = b"inference-qos-v1\nPOST\n/v1/chat/completions\n";
const AUDIENCE_BYTES: usize = 16;

const FORBIDDEN_BODY_FIELDS: &[&str] = &[
    "priority",
    "qos",
    "vllm_xargs",
    "extra_args",
    "kv_transfer_params",
    "ec_transfer_params",
    "request_id",
    "session_id",
    "cache_salt",
    "best_of",
    "core_parameters",
    "overlay_slot",
    "weightless_steer",
    "_grammar_from_parser",
    "_spark_qos_v1",
    "untrusted_spans",
    "untrusted_image_indices",
];

/// Validated, immutable QoS v1 verifier configuration loaded at startup.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifierConfig {
    public_key: [u8; 32],
    targets: BTreeMap<String, String>,
    vip_slots: usize,
}

impl fmt::Debug for VerifierConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifierConfig")
            .field("public_key", &"<redacted>")
            .field("targets", &self.targets)
            .field("vip_slots", &self.vip_slots)
            .finish()
    }
}

impl VerifierConfig {
    /// Parses and validates a SHA-256-pinned verifier JSON document.
    pub fn from_bytes(raw: &[u8], expected_sha256: &str) -> Result<Self> {
        if raw.is_empty() {
            return Err(invalid_config("QoS verifier config is empty"));
        }
        if raw.len() > MAX_VERIFIER_CONFIG_BYTES {
            return Err(invalid_config("QoS verifier config exceeds 64 KiB limit"));
        }
        let expected_digest =
            decode_hex_lower::<32>(expected_sha256.as_bytes()).ok_or_else(|| {
                invalid_config(
                    "QoS verifier SHA-256 pin must be 64 lowercase hexadecimal characters",
                )
            })?;
        let actual_digest = digest(&SHA256, raw);
        if !constant_time_eq_32(actual_digest.as_ref(), &expected_digest) {
            return Err(invalid_config("QoS verifier config SHA-256 digest mismatch"));
        }
        let text = std::str::from_utf8(raw)
            .map_err(|_| invalid_config("QoS verifier config must be valid UTF-8"))?;
        let mut deserializer = serde_json::Deserializer::from_str(text);
        let config = VerifierConfigSeed
            .deserialize(&mut deserializer)
            .map_err(|err| invalid_config(format!("invalid QoS verifier config JSON: {err}")))?;
        deserializer
            .end()
            .map_err(|_| invalid_config("trailing content after QoS verifier config JSON"))?;
        Ok(config)
    }

    /// Number of active scheduling seats reserved for VIP admissions.
    pub fn vip_slots(&self) -> usize {
        self.vip_slots
    }

    /// Trusted mapping from served engine aliases to canonical QoS product IDs.
    pub fn targets(&self) -> &BTreeMap<String, String> {
        &self.targets
    }
}

/// Ingress rejection category returned by [`Gate::verify`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Denial {
    Forbidden,
    BadRequest,
    TooLarge,
    Unavailable,
}

impl fmt::Display for Denial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forbidden => f.write_str("QoS grant verification failed"),
            Self::BadRequest => f.write_str("invalid signed QoS chat request body"),
            Self::TooLarge => f.write_str("signed QoS request body exceeds maximum size"),
            Self::Unavailable => f.write_str("QoS verifier is temporarily unavailable"),
        }
    }
}

impl std::error::Error for Denial {}

trait Clock: Send + Sync {
    fn wall_now(&self) -> Option<Duration>;
    fn mono_now(&self) -> Instant;
}

struct SystemClock;

impl Clock for SystemClock {
    fn wall_now(&self) -> Option<Duration> {
        SystemTime::now().duration_since(UNIX_EPOCH).ok()
    }

    fn mono_now(&self) -> Instant {
        Instant::now()
    }
}

struct ReplayState {
    last_second: u64,
    used: HashMap<[u8; 16], u64>,
    expiry: BinaryHeap<Reverse<(u64, [u8; 16])>>,
}

/// Shared tracker counting verified grants currently in transit between
/// [`Gate::verify_tracked`] and [`crate::server::runtime`]'s worker enqueue.
pub(crate) type InTransitScopes = Arc<Mutex<HashMap<Scope, usize>>>;

/// RAII guard holding an in-transit scope reference until worker enqueue records
/// the grant or the request terminates before enqueue.
pub(crate) struct InTransitScopeGuard {
    in_transit: InTransitScopes,
    scope: Scope,
}

impl fmt::Debug for InTransitScopeGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InTransitScopeGuard")
            .field("scope", &self.scope)
            .finish()
    }
}

impl Drop for InTransitScopeGuard {
    fn drop(&mut self) {
        let mut map = self.in_transit.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = map.get_mut(&self.scope) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                map.remove(&self.scope);
            }
        }
    }
}

/// Thread-safe, per-listener signed QoS v1 grant verifier with bounded replay protection.
pub(crate) struct Gate {
    public_key: [u8; 32],
    targets: BTreeMap<String, Arc<str>>,
    audience: Arc<str>,
    // Fixed boot wall-to-monotonic anchor keeps window conversion stable across dispatches.
    boot_wall: Duration,
    boot_mono: Instant,
    replay_limit: usize,
    clock: Arc<dyn Clock>,
    replay: Mutex<ReplayState>,
    in_transit: InTransitScopes,
    #[cfg(test)]
    before_body_validate: Option<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    after_body_validate: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl fmt::Debug for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("audience", &"<redacted>")
            .field("public_key", &"<redacted>")
            .field("targets", &self.targets)
            .field("replay_limit", &self.replay_limit)
            .finish()
    }
}

impl Gate {
    /// Creates a verifier bound to a fresh random audience for this listener boot.
    pub(crate) fn new(config: &VerifierConfig) -> Result<Self> {
        Self::with_clock_and_limit(config, Arc::new(SystemClock), MAX_REPLAY_ENTRIES)
    }

    fn with_clock_and_limit(
        config: &VerifierConfig,
        clock: Arc<dyn Clock>,
        replay_limit: usize,
    ) -> Result<Self> {
        let mut random_bytes = [0u8; AUDIENCE_BYTES];
        SystemRandom::new()
            .fill(&mut random_bytes)
            .map_err(|_| {
                Error::execution(
                    ExecutionError::State,
                    "failed to generate random QoS listener audience",
                )
            })?;
        let audience: Arc<str> = Arc::from(encode_hex_lower(&random_bytes));
        let boot_wall = clock.wall_now().ok_or_else(|| {
            Error::admission(
                AdmissionError::Unavailable,
                "system wall clock is before Unix epoch",
            )
        })?;
        let boot_mono = clock.mono_now();
        let targets = config
            .targets
            .iter()
            .map(|(alias, model)| (alias.clone(), Arc::from(model.as_str())))
            .collect();
        Ok(Self {
            public_key: config.public_key,
            targets,
            audience,
            boot_wall,
            boot_mono,
            replay_limit,
            clock,
            replay: Mutex::new(ReplayState {
                last_second: boot_wall.as_secs(),
                used: HashMap::new(),
                expiry: BinaryHeap::new(),
            }),
            in_transit: Arc::new(Mutex::new(HashMap::new())),
            #[cfg(test)]
            before_body_validate: None,
            #[cfg(test)]
            after_body_validate: None,
        })
    }

    /// Returns the shared in-transit scope tracker consulted before idle scope eviction.
    pub(crate) fn in_transit_tracker(&self) -> InTransitScopes {
        Arc::clone(&self.in_transit)
    }

    #[cfg(test)]
    fn with_body_hooks(
        mut self,
        before_body_validate: Option<Arc<dyn Fn() + Send + Sync>>,
        after_body_validate: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        self.before_body_validate = before_body_validate;
        self.after_body_validate = after_body_validate;
        self
    }

    /// Returns the random audience minted for this listener instance.
    pub(crate) fn audience(&self) -> &str {
        &self.audience
    }

    /// Performs non-consuming, reject-only preflight validation of an `X-Inference-QoS`
    /// header before buffering the request body.
    ///
    /// Validates header length, single-dot framing, canonical unpadded base64url payload
    /// and 64-byte signature encoding, strict claim JSON (audience, target/model mapping,
    /// integer literals, and claim bounds), and read-only wall-clock rollback, freshness,
    /// live replay, and live replay-store saturation checks without inserting nonces,
    /// pruning entries, or advancing `last_second`.
    ///
    /// Because Ed25519 signs the exact SHA-256 digest of the request body, this method
    /// never verifies the cryptographic signature and never authorizes a grant. A caller
    /// that can read `X-Inference-QoS-Audience` and forge a fresh, schema-valid header
    /// with a 64-byte bogus signature still passes preflight and is rejected only by
    /// [`Gate::verify`] after body upload; callers must retain upload concurrency, timeout,
    /// and transport authorization controls.
    pub(crate) fn preflight_header(&self, header: &[u8]) -> std::result::Result<(), Denial> {
        let envelope = parse_header_envelope(header)?;
        let claim = parse_claim(&envelope.payload_bytes, &self.audience, &self.targets)?;
        let state = self.replay.lock().map_err(|_| Denial::Unavailable)?;
        self.check_replay_readonly(&state, &claim)
    }

    /// Verifies an `X-Inference-QoS` header against the exact `POST /v1/chat/completions` body.
    #[cfg(test)]
    pub(crate) fn verify(
        &self,
        header: &[u8],
        body: &[u8],
    ) -> std::result::Result<Grant, Denial> {
        self.verify_tracked(header, body)
            .map(|(grant, _guard)| grant)
    }

    /// Verifies an `X-Inference-QoS` header against the exact `POST /v1/chat/completions`
    /// body and returns an [`InTransitScopeGuard`] held until worker enqueue observes the grant.
    pub(crate) fn verify_tracked(
        &self,
        header: &[u8],
        body: &[u8],
    ) -> std::result::Result<(Grant, InTransitScopeGuard), Denial> {
        if header.is_empty() || header.len() > MAX_HEADER_BYTES {
            return Err(Denial::Forbidden);
        }
        if body.len() > MAX_BODY_BYTES {
            return Err(Denial::TooLarge);
        }

        let envelope = parse_header_envelope(header)?;

        let body_digest = digest(&SHA256, body);
        let digest_bytes: [u8; 32] = body_digest
            .as_ref()
            .try_into()
            .expect("SHA-256 digest length is always 32 bytes");
        let body_digest_hex = encode_hex_lower_32(&digest_bytes);

        let mut signing_input = Vec::with_capacity(
            SIGNING_PREFIX.len() + body_digest_hex.len() + 1 + envelope.payload_b64.len(),
        );
        signing_input.extend_from_slice(SIGNING_PREFIX);
        signing_input.extend_from_slice(&body_digest_hex);
        signing_input.push(b'\n');
        signing_input.extend_from_slice(envelope.payload_b64);

        UnparsedPublicKey::new(&ED25519, &self.public_key)
            .verify(&signing_input, &envelope.signature_bytes)
            .map_err(|_| Denial::Forbidden)?;

        let claim = parse_claim(&envelope.payload_bytes, &self.audience, &self.targets)?;

        // Cheap preflight under the replay lock avoids body parsing and transient key-set
        // allocations on expired, future, replayed, clock-rolled-back, or saturated requests.
        {
            let mut state = self.replay.lock().map_err(|_| Denial::Unavailable)?;
            self.check_replay_state(&mut state, &claim)?;
        }

        #[cfg(test)]
        if let Some(hook) = &self.before_body_validate {
            hook();
        }
        validate_body(body, &claim.target)?;
        #[cfg(test)]
        if let Some(hook) = &self.after_body_validate {
            hook();
        }

        // Authoritative atomic re-check and nonce commit after unlocked body validation.
        let mut state = self.replay.lock().map_err(|_| Denial::Unavailable)?;
        self.check_replay_state(&mut state, &claim)?;

        let rolling = match claim.rolling {
            Some(window) => self.convert_window(window)?,
            None => None,
        };
        let monthly = match claim.monthly {
            Some(window) => self.convert_window(window)?,
            None => None,
        };

        let scope = Scope {
            subject: claim.subject,
            model: claim.model,
        };
        {
            let mut transit = self.in_transit.lock().unwrap_or_else(|e| e.into_inner());
            *transit.entry(scope.clone()).or_insert(0) += 1;
        }
        let guard = InTransitScopeGuard {
            in_transit: Arc::clone(&self.in_transit),
            scope: scope.clone(),
        };

        state.used.insert(claim.nonce, claim.exp);
        state.expiry.push(Reverse((claim.exp, claim.nonce)));
        drop(state);

        Ok((
            Grant {
                scope,
                revision: claim.revision,
                lane: claim.lane,
                batch_wait: Duration::from_secs(claim.batch_wait_s),
                max_concurrent: claim.max_concurrent,
                rolling,
                monthly,
                audience: Arc::clone(&self.audience),
                nonce: claim.nonce,
            },
            guard,
        ))
    }

    fn check_replay_readonly(
        &self,
        state: &ReplayState,
        claim: &ParsedClaim,
    ) -> std::result::Result<(), Denial> {
        let now_secs = self
            .clock
            .wall_now()
            .ok_or(Denial::Unavailable)?
            .as_secs();
        if now_secs < state.last_second {
            return Err(Denial::Unavailable);
        }
        if claim.iat > now_secs || now_secs >= claim.exp {
            return Err(Denial::Forbidden);
        }
        if state
            .used
            .get(&claim.nonce)
            .is_some_and(|&exp| exp > now_secs)
        {
            return Err(Denial::Forbidden);
        }
        if state.used.len() >= self.replay_limit
            && state
                .expiry
                .peek()
                .is_none_or(|&Reverse((earliest_exp, _))| earliest_exp > now_secs)
        {
            return Err(Denial::Unavailable);
        }
        Ok(())
    }

    fn check_replay_state(
        &self,
        state: &mut ReplayState,
        claim: &ParsedClaim,
    ) -> std::result::Result<(), Denial> {
        // Read wall clock under the replay lock so concurrent threads crossing a second
        // boundary cannot observe out-of-order timestamps and trigger false rollback errors.
        let now_secs = self
            .clock
            .wall_now()
            .ok_or(Denial::Unavailable)?
            .as_secs();
        if now_secs < state.last_second {
            return Err(Denial::Unavailable);
        }
        state.last_second = now_secs;

        if claim.iat > now_secs || now_secs >= claim.exp {
            return Err(Denial::Forbidden);
        }

        while let Some(&Reverse((exp, nonce))) = state.expiry.peek() {
            if exp > now_secs {
                break;
            }
            state.expiry.pop();
            state.used.remove(&nonce);
        }

        if state.used.contains_key(&claim.nonce) {
            return Err(Denial::Forbidden);
        }

        if state.used.len() >= self.replay_limit {
            return Err(Denial::Unavailable);
        }

        Ok(())
    }

    fn convert_window(&self, raw: RawWindow) -> std::result::Result<Option<Window>, Denial> {
        let until_wall = Duration::from_secs(raw.until);
        let until = if until_wall >= self.boot_wall {
            let delta = until_wall - self.boot_wall;
            self.boot_mono.checked_add(delta).ok_or(Denial::Unavailable)?
        } else {
            let delta = self.boot_wall - until_wall;
            match self.boot_mono.checked_sub(delta) {
                Some(instant) => instant,
                // Window expired before listener boot and precedes the monotonic origin.
                None => return Ok(None),
            }
        };
        Ok(Some(Window {
            tps: raw.tps,
            until,
        }))
    }
}

struct ParsedHeader<'a> {
    payload_b64: &'a [u8],
    payload_bytes: Vec<u8>,
    signature_bytes: [u8; 64],
}

fn parse_header_envelope(header: &[u8]) -> std::result::Result<ParsedHeader<'_>, Denial> {
    if header.is_empty() || header.len() > MAX_HEADER_BYTES {
        return Err(Denial::Forbidden);
    }
    let dot = header
        .iter()
        .position(|&byte| byte == b'.')
        .ok_or(Denial::Forbidden)?;
    let payload_b64 = &header[..dot];
    let sig_b64 = &header[dot + 1..];
    if payload_b64.is_empty() || sig_b64.is_empty() || sig_b64.contains(&b'.') {
        return Err(Denial::Forbidden);
    }
    let signature_raw = decode_base64url(sig_b64).ok_or(Denial::Forbidden)?;
    let signature_bytes: [u8; 64] = signature_raw.try_into().map_err(|_| Denial::Forbidden)?;
    let payload_bytes = decode_base64url(payload_b64).ok_or(Denial::Forbidden)?;
    Ok(ParsedHeader {
        payload_b64,
        payload_bytes,
        signature_bytes,
    })
}

fn invalid_config(message: impl Into<String>) -> Error {
    Error::admission(AdmissionError::Invalid, message)
}

fn constant_time_eq_32(left: &[u8], right: &[u8; 32]) -> bool {
    if left.len() != 32 {
        return false;
    }
    let mut diff = 0u8;
    for (&a, &b) in left.iter().zip(right.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

fn is_valid_name(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..].iter().all(|&byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'/' | b'-')
    })
}

fn decode_hex_lower<const N: usize>(bytes: &[u8]) -> Option<[u8; N]> {
    if bytes.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for (index, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble_lower(bytes[index * 2])?;
        let lo = hex_nibble_lower(bytes[index * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble_lower(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn encode_hex_lower_32(bytes: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (index, &byte) in bytes.iter().enumerate() {
        out[index * 2] = HEX[(byte >> 4) as usize];
        out[index * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    out
}

fn decode_base64url(input: &[u8]) -> Option<Vec<u8>> {
    if input.is_empty() {
        return None;
    }
    if !input
        .iter()
        .all(|&byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        return None;
    }
    URL_SAFE_NO_PAD.decode(input).ok()
}

fn parse_exact_json_u64(token: &str) -> Option<u64> {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    token.parse::<u64>().ok()
}

struct JsonStringSeed;

impl<'de> DeserializeSeed<'de> for JsonStringSeed {
    type Value = Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error> {
        struct StringVisitor;

        impl<'de> Visitor<'de> for StringVisitor {
            type Value = Cow<'de, str>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON string")
            }

            fn visit_borrowed_str<E: serde::de::Error>(
                self,
                v: &'de str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Borrowed(v))
            }

            fn visit_str<E: serde::de::Error>(
                self,
                v: &str,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(v.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(
                self,
                v: String,
            ) -> std::result::Result<Self::Value, E> {
                Ok(Cow::Owned(v))
            }
        }

        deserializer.deserialize_str(StringVisitor)
    }
}

struct ExactU64Seed;

impl<'de> DeserializeSeed<'de> for ExactU64Seed {
    type Value = u64;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        let raw: &'de RawValue = serde::Deserialize::deserialize(deserializer)?;
        parse_exact_json_u64(raw.get())
            .ok_or_else(|| serde::de::Error::custom("expected an exact nonnegative JSON integer"))
    }
}

struct NullableExactU64Seed;

impl<'de> DeserializeSeed<'de> for NullableExactU64Seed {
    type Value = Option<u64>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        let raw: &'de RawValue = serde::Deserialize::deserialize(deserializer)?;
        let token = raw.get();
        if token == "null" {
            return Ok(None);
        }
        parse_exact_json_u64(token)
            .map(Some)
            .ok_or_else(|| {
                serde::de::Error::custom("expected null or an exact nonnegative JSON integer")
            })
    }
}

struct StrictFalseSeed;

impl<'de> DeserializeSeed<'de> for StrictFalseSeed {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct FalseVisitor;

        impl<'de> Visitor<'de> for FalseVisitor {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("boolean false")
            }

            fn visit_bool<E: serde::de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
                if v {
                    Err(E::custom("use_beam_search must be false"))
                } else {
                    Ok(())
                }
            }
        }

        deserializer.deserialize_bool(FalseVisitor)
    }
}

struct TargetsSeed;

impl<'de> DeserializeSeed<'de> for TargetsSeed {
    type Value = BTreeMap<String, String>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct TargetsVisitor;

        impl<'de> Visitor<'de> for TargetsVisitor {
            type Value = BTreeMap<String, String>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a non-empty target mapping object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut targets = BTreeMap::new();
                while let Some(alias) = map.next_key_seed(JsonStringSeed)? {
                    if !is_valid_name(&alias) {
                        return Err(serde::de::Error::custom("invalid target alias name"));
                    }
                    let model = map.next_value_seed(JsonStringSeed)?;
                    if !is_valid_name(&model) {
                        return Err(serde::de::Error::custom("invalid canonical model name"));
                    }
                    if targets
                        .insert(alias.into_owned(), model.into_owned())
                        .is_some()
                    {
                        return Err(serde::de::Error::custom("duplicate key in targets"));
                    }
                }
                if targets.is_empty() {
                    return Err(serde::de::Error::custom("targets must not be empty"));
                }
                Ok(targets)
            }
        }

        deserializer.deserialize_map(TargetsVisitor)
    }
}

struct VerifierConfigSeed;

impl<'de> DeserializeSeed<'de> for VerifierConfigSeed {
    type Value = VerifierConfig;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct ConfigVisitor;

        impl<'de> Visitor<'de> for ConfigVisitor {
            type Value = VerifierConfig;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a QoS verifier configuration JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut version: Option<u64> = None;
                let mut public_key: Option<[u8; 32]> = None;
                let mut targets: Option<BTreeMap<String, String>> = None;
                let mut vip_slots: Option<usize> = None;

                while let Some(key) = map.next_key_seed(JsonStringSeed)? {
                    match key.as_ref() {
                        "v" => {
                            if version.is_some() {
                                return Err(serde::de::Error::custom("duplicate key v"));
                            }
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if value != CONFIG_VERSION {
                                return Err(serde::de::Error::custom("unsupported verifier version"));
                            }
                            version = Some(value);
                        }
                        "public_key" => {
                            if public_key.is_some() {
                                return Err(serde::de::Error::custom("duplicate key public_key"));
                            }
                            let encoded = map.next_value_seed(JsonStringSeed)?;
                            let decoded = decode_base64url(encoded.as_bytes()).ok_or_else(|| {
                                serde::de::Error::custom(
                                    "public_key must be canonical unpadded base64url",
                                )
                            })?;
                            let raw_key: [u8; 32] = decoded.try_into().map_err(|_| {
                                serde::de::Error::custom(
                                    "public_key must decode to 32 raw Ed25519 bytes",
                                )
                            })?;
                            public_key = Some(raw_key);
                        }
                        "targets" => {
                            if targets.is_some() {
                                return Err(serde::de::Error::custom("duplicate key targets"));
                            }
                            targets = Some(map.next_value_seed(TargetsSeed)?);
                        }
                        "vip_slots" => {
                            if vip_slots.is_some() {
                                return Err(serde::de::Error::custom("duplicate key vip_slots"));
                            }
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if value > MAX_VIP_SLOTS {
                                return Err(serde::de::Error::custom(
                                    "vip_slots exceeds maximum value",
                                ));
                            }
                            vip_slots = Some(value as usize);
                        }
                        _ => {
                            return Err(serde::de::Error::custom(
                                "unknown field in verifier config",
                            ));
                        }
                    }
                }

                if version.is_none() {
                    return Err(serde::de::Error::custom("missing required field v"));
                }
                let public_key = public_key.ok_or_else(|| {
                    serde::de::Error::custom("missing required field public_key")
                })?;
                let targets = targets
                    .ok_or_else(|| serde::de::Error::custom("missing required field targets"))?;
                let vip_slots = vip_slots
                    .ok_or_else(|| serde::de::Error::custom("missing required field vip_slots"))?;

                Ok(VerifierConfig {
                    public_key,
                    targets,
                    vip_slots,
                })
            }
        }

        deserializer.deserialize_map(ConfigVisitor)
    }
}

#[derive(Clone, Copy)]
struct RawWindow {
    tps: u32,
    until: u64,
}

struct NullableWindowSeed;

impl<'de> DeserializeSeed<'de> for NullableWindowSeed {
    type Value = Option<RawWindow>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct WindowVisitor;

        impl<'de> Visitor<'de> for WindowVisitor {
            type Value = Option<RawWindow>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("null or a QoS rate window object")
            }

            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut tps: Option<u32> = None;
                let mut until: Option<u64> = None;
                while let Some(key) = map.next_key_seed(JsonStringSeed)? {
                    match key.as_ref() {
                        "tps" => {
                            if tps.is_some() {
                                return Err(serde::de::Error::custom("duplicate key tps"));
                            }
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if !(1..=MAX_TPS).contains(&value) {
                                return Err(serde::de::Error::custom("tps out of range"));
                            }
                            tps = Some(value as u32);
                        }
                        "until" => {
                            if until.is_some() {
                                return Err(serde::de::Error::custom("duplicate key until"));
                            }
                            until = Some(map.next_value_seed(ExactU64Seed)?);
                        }
                        _ => {
                            return Err(serde::de::Error::custom("unknown key in window"));
                        }
                    }
                }
                let tps = tps.ok_or_else(|| serde::de::Error::custom("missing tps"))?;
                let until = until.ok_or_else(|| serde::de::Error::custom("missing until"))?;
                Ok(Some(RawWindow { tps, until }))
            }
        }

        deserializer.deserialize_any(WindowVisitor)
    }
}

struct ParsedClaim {
    nonce: [u8; 16],
    iat: u64,
    exp: u64,
    subject: [u8; 16],
    model: Arc<str>,
    target: String,
    revision: u64,
    lane: Lane,
    batch_wait_s: u64,
    max_concurrent: Option<u16>,
    rolling: Option<RawWindow>,
    monthly: Option<RawWindow>,
}

struct ClaimSeed<'a> {
    expected_audience: &'a str,
    targets: &'a BTreeMap<String, Arc<str>>,
}

impl<'de> DeserializeSeed<'de> for ClaimSeed<'_> {
    type Value = ParsedClaim;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct ClaimVisitor<'a> {
            expected_audience: &'a str,
            targets: &'a BTreeMap<String, Arc<str>>,
        }

        impl<'de> Visitor<'de> for ClaimVisitor<'_> {
            type Value = ParsedClaim;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a QoS v1 claim JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut v: Option<u64> = None;
                let mut aud: Option<Cow<'de, str>> = None;
                let mut nonce: Option<[u8; 16]> = None;
                let mut iat: Option<u64> = None;
                let mut exp: Option<u64> = None;
                let mut subject: Option<[u8; 16]> = None;
                let mut model: Option<Cow<'de, str>> = None;
                let mut target: Option<Cow<'de, str>> = None;
                let mut revision: Option<u64> = None;
                let mut lane: Option<Lane> = None;
                let mut batch_wait_s: Option<u64> = None;
                let mut max_concurrent: Option<Option<u16>> = None;
                let mut rolling: Option<Option<RawWindow>> = None;
                let mut monthly: Option<Option<RawWindow>> = None;

                while let Some(key) = map.next_key_seed(JsonStringSeed)? {
                    match key.as_ref() {
                        "v" => {
                            if v.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if value != GRANT_VERSION {
                                return Err(serde::de::Error::custom("invalid claim version"));
                            }
                            v = Some(value);
                        }
                        "aud" => {
                            if aud.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            aud = Some(map.next_value_seed(JsonStringSeed)?);
                        }
                        "nonce" => {
                            if nonce.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(JsonStringSeed)?;
                            nonce = Some(
                                decode_hex_lower::<16>(value.as_bytes())
                                    .ok_or_else(|| serde::de::Error::custom("invalid nonce"))?,
                            );
                        }
                        "iat" => {
                            if iat.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            iat = Some(map.next_value_seed(ExactU64Seed)?);
                        }
                        "exp" => {
                            if exp.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            exp = Some(map.next_value_seed(ExactU64Seed)?);
                        }
                        "subject" => {
                            if subject.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(JsonStringSeed)?;
                            subject = Some(
                                decode_hex_lower::<16>(value.as_bytes())
                                    .ok_or_else(|| serde::de::Error::custom("invalid subject"))?,
                            );
                        }
                        "model" => {
                            if model.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            model = Some(map.next_value_seed(JsonStringSeed)?);
                        }
                        "target" => {
                            if target.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            target = Some(map.next_value_seed(JsonStringSeed)?);
                        }
                        "revision" => {
                            if revision.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if value > MAX_REVISION {
                                return Err(serde::de::Error::custom("revision out of range"));
                            }
                            revision = Some(value);
                        }
                        "lane" => {
                            if lane.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(JsonStringSeed)?;
                            lane = Some(match value.as_ref() {
                                "vip" => Lane::Vip,
                                "default" => Lane::Default,
                                "batch" => Lane::Batch,
                                _ => return Err(serde::de::Error::custom("invalid lane")),
                            });
                        }
                        "batch_wait_s" => {
                            if batch_wait_s.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            batch_wait_s = Some(map.next_value_seed(ExactU64Seed)?);
                        }
                        "max_concurrent" => {
                            if max_concurrent.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            let value = map.next_value_seed(NullableExactU64Seed)?;
                            let parsed = match value {
                                None => None,
                                Some(limit) if (1..=MAX_CONCURRENT).contains(&limit) => {
                                    Some(limit as u16)
                                }
                                Some(_) => {
                                    return Err(serde::de::Error::custom(
                                        "max_concurrent out of range",
                                    ));
                                }
                            };
                            max_concurrent = Some(parsed);
                        }
                        "rolling_5h" => {
                            if rolling.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            rolling = Some(map.next_value_seed(NullableWindowSeed)?);
                        }
                        "monthly" => {
                            if monthly.is_some() {
                                return Err(serde::de::Error::custom("duplicate key"));
                            }
                            monthly = Some(map.next_value_seed(NullableWindowSeed)?);
                        }
                        _ => {
                            return Err(serde::de::Error::custom("unknown claim field"));
                        }
                    }
                }

                let _ = v.ok_or_else(|| serde::de::Error::custom("missing v"))?;
                let aud = aud.ok_or_else(|| serde::de::Error::custom("missing aud"))?;
                if aud.as_ref() != self.expected_audience {
                    return Err(serde::de::Error::custom("audience mismatch"));
                }
                let nonce = nonce.ok_or_else(|| serde::de::Error::custom("missing nonce"))?;
                let iat = iat.ok_or_else(|| serde::de::Error::custom("missing iat"))?;
                let exp = exp.ok_or_else(|| serde::de::Error::custom("missing exp"))?;
                let min_exp = iat
                    .checked_add(1)
                    .ok_or_else(|| serde::de::Error::custom("iat overflow"))?;
                let max_exp = iat
                    .checked_add(MAX_EXP_WINDOW_SECS)
                    .ok_or_else(|| serde::de::Error::custom("iat overflow"))?;
                if !(min_exp..=max_exp).contains(&exp) {
                    return Err(serde::de::Error::custom("exp window out of range"));
                }

                let subject = subject.ok_or_else(|| serde::de::Error::custom("missing subject"))?;
                let model = model.ok_or_else(|| serde::de::Error::custom("missing model"))?;
                let target = target.ok_or_else(|| serde::de::Error::custom("missing target"))?;
                let canonical_model = self
                    .targets
                    .get(target.as_ref())
                    .filter(|expected| expected.as_ref() == model.as_ref())
                    .cloned()
                    .ok_or_else(|| serde::de::Error::custom("target/model mapping mismatch"))?;

                let revision =
                    revision.ok_or_else(|| serde::de::Error::custom("missing revision"))?;
                let lane = lane.ok_or_else(|| serde::de::Error::custom("missing lane"))?;
                let batch_wait_s =
                    batch_wait_s.ok_or_else(|| serde::de::Error::custom("missing batch_wait_s"))?;
                let max_wait = match lane {
                    Lane::Batch => MAX_BATCH_WAIT_SECS,
                    Lane::Vip | Lane::Default => 0,
                };
                if batch_wait_s > max_wait {
                    return Err(serde::de::Error::custom("batch_wait_s out of range"));
                }

                let max_concurrent = max_concurrent
                    .ok_or_else(|| serde::de::Error::custom("missing max_concurrent"))?;
                let rolling =
                    rolling.ok_or_else(|| serde::de::Error::custom("missing rolling_5h"))?;
                if let Some(window) = rolling {
                    let max_until = iat
                        .checked_add(MAX_ROLLING_WINDOW_SECS)
                        .ok_or_else(|| serde::de::Error::custom("rolling until overflow"))?;
                    if !(min_exp..=max_until).contains(&window.until) {
                        return Err(serde::de::Error::custom("rolling until out of range"));
                    }
                }

                let monthly =
                    monthly.ok_or_else(|| serde::de::Error::custom("missing monthly"))?;
                if let Some(window) = monthly {
                    let max_until = iat
                        .checked_add(MAX_MONTHLY_WINDOW_SECS)
                        .ok_or_else(|| serde::de::Error::custom("monthly until overflow"))?;
                    if !(min_exp..=max_until).contains(&window.until) {
                        return Err(serde::de::Error::custom("monthly until out of range"));
                    }
                }

                Ok(ParsedClaim {
                    nonce,
                    iat,
                    exp,
                    subject,
                    model: canonical_model,
                    target: target.into_owned(),
                    revision,
                    lane,
                    batch_wait_s,
                    max_concurrent,
                    rolling,
                    monthly,
                })
            }
        }

        deserializer.deserialize_map(ClaimVisitor {
            expected_audience: self.expected_audience,
            targets: self.targets,
        })
    }
}

fn parse_claim(
    payload_bytes: &[u8],
    expected_audience: &str,
    targets: &BTreeMap<String, Arc<str>>,
) -> std::result::Result<ParsedClaim, Denial> {
    let text = std::str::from_utf8(payload_bytes).map_err(|_| Denial::Forbidden)?;
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let claim = ClaimSeed {
        expected_audience,
        targets,
    }
    .deserialize(&mut deserializer)
    .map_err(|_| Denial::Forbidden)?;
    deserializer.end().map_err(|_| Denial::Forbidden)?;
    Ok(claim)
}

const SMALL_KEY_CAP: usize = 8;
const PACKED_OFFSET_BITS: u32 = 26;
const PACKED_OFFSET_MASK: u32 = (1 << PACKED_OFFSET_BITS) - 1;
const PACKED_MAX_INLINE_LEN: usize = 62;
const PACKED_OVERFLOW_TAG: u32 = 63;
const ESCAPED_SOURCE_BIT: u32 = 1 << 31;

#[derive(Clone, Copy)]
struct OverflowKey {
    // High bit 0 slices into `source`; high bit 1 slices into `escaped`.
    tagged_offset: u32,
    len: u32,
}

/// Compact duplicate-key detector backed by stack storage for small objects (up to
/// [`SMALL_KEY_CAP`] keys) and 4-byte packed source handles for larger objects.
struct KeySet<'de> {
    source: &'de str,
    small: [u32; SMALL_KEY_CAP],
    small_len: usize,
    large: Vec<u32>,
    overflow: Vec<OverflowKey>,
    escaped: String,
}

impl<'de> KeySet<'de> {
    fn new(source: &'de str) -> Self {
        Self {
            source,
            small: [0; SMALL_KEY_CAP],
            small_len: 0,
            large: Vec::new(),
            overflow: Vec::new(),
            escaped: String::new(),
        }
    }

    fn resolve(&self, handle: u32) -> &str {
        resolve_key(self.source, &self.overflow, &self.escaped, handle)
    }

    fn insert(&mut self, key: &Cow<'de, str>) -> std::result::Result<bool, &'static str> {
        let key_str = key.as_ref();
        if self.large.is_empty() {
            for &existing in &self.small[..self.small_len] {
                if self.resolve(existing) == key_str {
                    return Ok(false);
                }
            }
        }
        let handle = self.encode(key)?;
        if self.large.is_empty() && self.small_len < SMALL_KEY_CAP {
            self.small[self.small_len] = handle;
            self.small_len += 1;
        } else {
            if self.large.is_empty() {
                self.large.reserve(SMALL_KEY_CAP + 1);
                self.large.extend_from_slice(&self.small[..self.small_len]);
            }
            self.large.push(handle);
        }
        Ok(true)
    }

    fn encode(&mut self, key: &Cow<'de, str>) -> std::result::Result<u32, &'static str> {
        if let Cow::Borrowed(slice) = key {
            let base = self.source.as_ptr() as usize;
            let end = base + self.source.len();
            let ptr = slice.as_ptr() as usize;
            if ptr >= base && ptr <= end && slice.len() <= end - ptr {
                let offset = ptr - base;
                if offset <= PACKED_OFFSET_MASK as usize && slice.len() <= PACKED_MAX_INLINE_LEN {
                    return Ok(((slice.len() as u32) << PACKED_OFFSET_BITS) | (offset as u32));
                }
                if offset < (ESCAPED_SOURCE_BIT as usize) {
                    if let Ok(len) = u32::try_from(slice.len()) {
                        return self.push_overflow(OverflowKey {
                            tagged_offset: offset as u32,
                            len,
                        });
                    }
                }
            }
        }
        let offset = self.escaped.len();
        let text = key.as_ref();
        let next_end = offset
            .checked_add(text.len())
            .ok_or("JSON key table overflow")?;
        if next_end >= (ESCAPED_SOURCE_BIT as usize) {
            return Err("JSON key table overflow");
        }
        let len = u32::try_from(text.len()).map_err(|_| "JSON key table overflow")?;
        self.escaped.push_str(text);
        self.push_overflow(OverflowKey {
            tagged_offset: ESCAPED_SOURCE_BIT | (offset as u32),
            len,
        })
    }

    fn push_overflow(&mut self, entry: OverflowKey) -> std::result::Result<u32, &'static str> {
        let index = self.overflow.len();
        if index > PACKED_OFFSET_MASK as usize {
            return Err("JSON key table overflow");
        }
        self.overflow.push(entry);
        Ok((PACKED_OVERFLOW_TAG << PACKED_OFFSET_BITS) | (index as u32))
    }

    fn finish(mut self) -> bool {
        if self.large.is_empty() {
            return true;
        }
        let source = self.source;
        let overflow = &self.overflow;
        let escaped = &self.escaped;
        self.large.sort_unstable_by(|&a, &b| {
            let sa = resolve_key(source, overflow, escaped, a);
            let sb = resolve_key(source, overflow, escaped, b);
            sa.len().cmp(&sb.len()).then_with(|| sa.cmp(sb))
        });
        for pair in self.large.windows(2) {
            if resolve_key(source, overflow, escaped, pair[0])
                == resolve_key(source, overflow, escaped, pair[1])
            {
                return false;
            }
        }
        true
    }
}

fn resolve_key<'a>(
    source: &'a str,
    overflow: &[OverflowKey],
    escaped: &'a str,
    handle: u32,
) -> &'a str {
    let tag = handle >> PACKED_OFFSET_BITS;
    let payload = (handle & PACKED_OFFSET_MASK) as usize;
    if tag != PACKED_OVERFLOW_TAG {
        let len = tag as usize;
        &source[payload..payload + len]
    } else {
        let entry = overflow[payload];
        let offset = (entry.tagged_offset & !ESCAPED_SOURCE_BIT) as usize;
        let len = entry.len as usize;
        if (entry.tagged_offset & ESCAPED_SOURCE_BIT) == 0 {
            &source[offset..offset + len]
        } else {
            &escaped[offset..offset + len]
        }
    }
}

#[derive(Clone, Copy)]
struct StrictJsonDiscard<'de> {
    source: &'de str,
}

impl<'de> DeserializeSeed<'de> for StrictJsonDiscard<'de> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StrictJsonDiscard<'de> {
    type Value = ();

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any strict JSON value")
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_f64<E: serde::de::Error>(self, value: f64) -> std::result::Result<Self::Value, E> {
        if value.is_finite() {
            Ok(())
        } else {
            Err(E::custom("non-finite JSON number"))
        }
    }

    fn visit_borrowed_str<E: serde::de::Error>(
        self,
        _: &'de str,
    ) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Self::Value, E> {
        Ok(())
    }

    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        while seq.next_element_seed(self)?.is_some() {}
        Ok(())
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        let mut seen = KeySet::new(self.source);
        while let Some(key) = map.next_key_seed(JsonStringSeed)? {
            if !seen.insert(&key).map_err(serde::de::Error::custom)? {
                return Err(serde::de::Error::custom("duplicate JSON object key"));
            }
            map.next_value_seed(self)?;
        }
        if !seen.finish() {
            return Err(serde::de::Error::custom("duplicate JSON object key"));
        }
        Ok(())
    }
}

struct BodySeed<'de> {
    source: &'de str,
}

impl<'de> DeserializeSeed<'de> for BodySeed<'de> {
    type Value = Cow<'de, str>;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct BodyVisitor<'de> {
            source: &'de str,
        }

        impl<'de> Visitor<'de> for BodyVisitor<'de> {
            type Value = Cow<'de, str>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a chat completion JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let mut seen = KeySet::new(self.source);
                let discard = StrictJsonDiscard {
                    source: self.source,
                };
                let mut model: Option<Cow<'de, str>> = None;
                let mut seen_n = false;
                let mut seen_beam = false;

                while let Some(key) = map.next_key_seed(JsonStringSeed)? {
                    if !seen.insert(&key).map_err(serde::de::Error::custom)? {
                        return Err(serde::de::Error::custom("duplicate top-level JSON key"));
                    }
                    if FORBIDDEN_BODY_FIELDS.contains(&key.as_ref()) {
                        return Err(serde::de::Error::custom("forbidden top-level control field"));
                    }
                    match key.as_ref() {
                        "model" => {
                            if model.is_some() {
                                return Err(serde::de::Error::custom(
                                    "duplicate top-level JSON key",
                                ));
                            }
                            model = Some(map.next_value_seed(JsonStringSeed)?);
                        }
                        "n" => {
                            if seen_n {
                                return Err(serde::de::Error::custom(
                                    "duplicate top-level JSON key",
                                ));
                            }
                            seen_n = true;
                            let value = map.next_value_seed(ExactU64Seed)?;
                            if value != 1 {
                                return Err(serde::de::Error::custom("n must be exact integer 1"));
                            }
                        }
                        "use_beam_search" => {
                            if seen_beam {
                                return Err(serde::de::Error::custom(
                                    "duplicate top-level JSON key",
                                ));
                            }
                            seen_beam = true;
                            map.next_value_seed(StrictFalseSeed)?;
                        }
                        _ => {
                            map.next_value_seed(discard)?;
                        }
                    }
                }

                if !seen.finish() {
                    return Err(serde::de::Error::custom("duplicate top-level JSON key"));
                }

                model.ok_or_else(|| serde::de::Error::custom("missing required field model"))
            }
        }

        deserializer.deserialize_map(BodyVisitor {
            source: self.source,
        })
    }
}

fn validate_body(body: &[u8], expected_target: &str) -> std::result::Result<(), Denial> {
    crate::security::validate_json_safety(body, crate::security::MAX_JSON_NESTING_DEPTH)
        .map_err(|_| Denial::BadRequest)?;
    let text = std::str::from_utf8(body).map_err(|_| Denial::BadRequest)?;
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let model = BodySeed { source: text }
        .deserialize(&mut deserializer)
        .map_err(|_| Denial::BadRequest)?;
    deserializer.end().map_err(|_| Denial::BadRequest)?;
    if model.as_ref() != expected_target {
        return Err(Denial::Forbidden);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
