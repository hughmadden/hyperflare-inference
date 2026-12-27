/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated payload-core envelopes and payload-relative executable access.
//!
//! One envelope carries a shared body, one signed body per prepared deployment, and one signed
//! body per rank. Every signature covers the exact serialized bytes of its body, and each parent
//! body commits to its children with SHA-256, so verification never parses and reserializes
//! before checking. A host serving one rank authenticates the shared body, its deployment, and
//! its own rank without reading another rank's bodies or payloads.
//!
//! Executable resources are one zstd frame per resource. Compressed bytes are authenticated by
//! signed compressed-chunk commitments and the payload catalog before the decoder consumes them.
//! The decoder enforces the signed decoded length, a bounded window, one complete frame, and no
//! trailing bytes.

use super::{
    invalid,
    schema::{self, wire},
};
use crate::Result;
use crate::runtime_core::Publisher;
use prost::Message;
use ring::{digest, signature};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Cursor, Read, Write};
use std::sync::Arc;

/// Compressed chunk size shared with executable resource records.
pub const CHUNK: usize = schema::MAX_CHUNK;
/// Bound on the in-memory convenience compression/open helpers. Streaming paths are bounded by
/// their buffers instead.
pub const MAX_IN_MEMORY: usize = 128 << 20;
/// Bound on compressed chunks accepted for one resource (4 TiB at the fixed chunk size).
const MAX_CHUNKS: u64 = 1 << 20;
/// Bound on compressed and decoded resource bytes.
const MAX_RESOURCE_BYTES: u64 = MAX_CHUNKS * CHUNK as u64;
/// Fixed zstd level and maximum decoder back-reference window.
const COMPRESSION_LEVEL: i32 = 3;
const WINDOW_LOG: u32 = 23;
/// Bounded input buffer used while feeding the zstd encoder.
const INPUT_BUFFER: usize = 1 << 20;

const KIND_CORE: u32 = 1;
const KIND_DEPLOYMENT: u32 = 2;
const KIND_RANK: u32 = 3;

fn fields(values: &[&[u8]]) -> Vec<u8> {
    let mut result = Vec::new();
    for value in values {
        result.extend_from_slice(&(value.len() as u64).to_le_bytes());
        result.extend_from_slice(value);
    }
    result
}

pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let digest = digest::digest(&digest::SHA256, bytes);
    let mut result = [0; 32];
    result.copy_from_slice(digest.as_ref());
    result
}

/// The signature identity of a publisher profile: SHA-256 of its Ed25519 public key.
pub fn fingerprint(public_key: &[u8; 32]) -> [u8; 32] {
    sha256(public_key)
}

/// Domain-separated message for one signed body. The domain remains byte-exact
/// so authenticated cores from earlier engines retain their signatures.
fn signature_message(
    core_id: &[u8],
    signer: &[u8],
    kind: u32,
    first: u32,
    second: u32,
    body: &[u8],
) -> Vec<u8> {
    fields(&[
        b"flare-package-signature-v5",
        &schema::FORMAT_VERSION.to_le_bytes(),
        core_id,
        signer,
        &kind.to_le_bytes(),
        &first.to_le_bytes(),
        &second.to_le_bytes(),
        body,
    ])
}

fn verify_signature(public_key: &[u8; 32], message: &[u8], signature: &[u8]) -> Result<()> {
    if signature.len() != 64 {
        return Err(invalid("core signature has the wrong length"));
    }
    signature::UnparsedPublicKey::new(&signature::ED25519, public_key)
        .verify(message, signature)
        .map_err(|_| invalid("core signature verification failed"))
}

fn check_commitment(commitment: &[u8], body: &[u8], what: &str) -> Result<()> {
    if commitment != sha256(body).as_slice() {
        return Err(invalid(format!("{what} differs from its commitment")));
    }
    Ok(())
}

/// Decode and bound-check an envelope without trusting anything it says.
pub fn envelope(bytes: &[u8]) -> Result<wire::ProtectedCore> {
    if bytes.len() > schema::MAX_ENVELOPE {
        return Err(invalid("core envelope exceeds its limit"));
    }
    let envelope = wire::ProtectedCore::decode(bytes)
        .map_err(|_| invalid("invalid payload core envelope"))?;
    if envelope.version != schema::FORMAT_VERSION {
        return Err(invalid("unsupported payload core format version"));
    }
    if envelope.core_id.len() != 32 || envelope.signer.len() != 32 {
        return Err(invalid(
            "core identity or signer fingerprint is malformed",
        ));
    }
    if envelope.core_body.len() > schema::MAX_BODY {
        return Err(invalid("core body exceeds its limit"));
    }
    if envelope.deployments.len() > 4096 || envelope.ranks.len() > 65536 {
        return Err(invalid("core envelope holds too many bodies"));
    }
    Ok(envelope)
}

/// What a core claims before any signature is verified: which key signed it and where it says
/// it was published. Callers resolve the signer's identity from this claim, then verify; nothing
/// here is trusted on its own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    /// Lowercase SHA-256 fingerprint of the signing key.
    pub signer: String,
    pub core_id: [u8; 32],
    pub namespace: String,
    pub official_source: String,
    pub development: bool,
    pub model_identity: String,
    pub hardware_identity: String,
}

impl Claim {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > schema::MAX_ENVELOPE {
            return Err(invalid("core envelope exceeds its limit"));
        }
        // Scan top-level envelope fields without copying every rank's serialized body.
        let mut cursor = bytes;
        let mut version = 0u32;
        let mut core_id_bytes = Vec::new();
        let mut signer = Vec::new();
        let mut core_body = Vec::new();
        let mut deployments = 0usize;
        let mut ranks = 0usize;
        let context = prost::encoding::DecodeContext::default();
        while !cursor.is_empty() {
            let (tag, wire_type) = prost::encoding::decode_key(&mut cursor)
                .map_err(|_| invalid("invalid payload core envelope"))?;
            match tag {
                1 => prost::encoding::uint32::merge(
                    wire_type,
                    &mut version,
                    &mut cursor,
                    context.clone(),
                ),
                2 => prost::encoding::bytes::merge(
                    wire_type,
                    &mut core_id_bytes,
                    &mut cursor,
                    context.clone(),
                ),
                3 => prost::encoding::bytes::merge(
                    wire_type,
                    &mut signer,
                    &mut cursor,
                    context.clone(),
                ),
                4 => prost::encoding::bytes::merge(
                    wire_type,
                    &mut core_body,
                    &mut cursor,
                    context.clone(),
                ),
                6 => {
                    if wire_type != prost::encoding::WireType::LengthDelimited {
                        return Err(invalid("invalid payload core envelope"));
                    }
                    deployments += 1;
                    if deployments > 4096 {
                        return Err(invalid("core envelope holds too many bodies"));
                    }
                    prost::encoding::skip_field(wire_type, tag, &mut cursor, context.clone())
                }
                7 => {
                    if wire_type != prost::encoding::WireType::LengthDelimited {
                        return Err(invalid("invalid payload core envelope"));
                    }
                    ranks += 1;
                    if ranks > 65536 {
                        return Err(invalid("core envelope holds too many bodies"));
                    }
                    prost::encoding::skip_field(wire_type, tag, &mut cursor, context.clone())
                }
                _ => prost::encoding::skip_field(wire_type, tag, &mut cursor, context.clone()),
            }
            .map_err(|_| invalid("invalid payload core envelope"))?;
        }
        if version != schema::FORMAT_VERSION {
            return Err(invalid("unsupported payload core format version"));
        }
        if core_id_bytes.len() != 32 || signer.len() != 32 {
            return Err(invalid(
                "core identity or signer fingerprint is malformed",
            ));
        }
        if core_body.len() > schema::MAX_BODY {
            return Err(invalid("core body exceeds its limit"));
        }
        let body = wire::CoreBody::decode(core_body.as_slice())
            .map_err(|_| invalid("invalid core body"))?;
        let publisher = body
            .publisher
            .as_ref()
            .ok_or_else(|| invalid("core has no publisher metadata"))?;
        schema::validate_publisher_metadata(publisher)?;
        let mut core_id = [0; 32];
        core_id.copy_from_slice(&core_id_bytes);
        Ok(Self {
            signer: hex(&signer),
            core_id,
            namespace: publisher.namespace.clone(),
            official_source: publisher.official_source.clone(),
            development: publisher.development,
            model_identity: body.model_identity,
            hardware_identity: body.hardware_identity,
        })
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// What one verification authenticates.
///
/// [`Selection::Catalog`] authenticates only the shared body and its payload catalog. It is
/// discovery, never execution: [`VerifiedCore::authorize`] rejects it, because no prepared
/// deployment, rank, or executable has been authenticated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Selection {
    Catalog,
    /// One prepared deployment. `rank: None` verifies every rank of that deployment, which is
    /// what a single-host multi-rank load needs; `Some(rank)` verifies one rank alone, which is
    /// what a host holding one rank's copy needs.
    Deployment {
        deployment: usize,
        rank: Option<u32>,
    },
}

/// Resolve the verification key by fingerprint. Namespace and name in a profile are claims; the
/// signed core body fixes the namespace, so a profile list may carry the same key under the
/// several namespaces a publisher promoted a core through. Profiles that disagree on the key
/// itself cannot match, and a namespace that no profile claims is still rejected by the caller's
/// identity comparison.
fn resolve_publisher<'a>(
    publishers: &'a [Publisher],
    signer: &[u8],
    namespace: Option<&str>,
) -> Result<&'a Publisher> {
    let mut found: Option<&Publisher> = None;
    for publisher in publishers {
        if fingerprint(&publisher.public_key) != signer {
            continue;
        }
        publisher.validate()?;
        if let Some(namespace) = namespace
            && publisher.namespace != namespace
        {
            continue;
        }
        match found {
            Some(previous) if previous != publisher => {
                return Err(invalid(
                    "conflicting publisher profiles for the signing key",
                ));
            }
            Some(_) => {}
            None => found = Some(publisher),
        }
    }
    found.ok_or_else(|| invalid("core signer is not a configured publisher"))
}

/// True when `publishers` resolves unambiguously to `expected` for its key and namespace.
pub(crate) fn publisher_authorized(publishers: &[Publisher], expected: &Publisher) -> Result<bool> {
    let signer = fingerprint(&expected.public_key);
    let resolved = resolve_publisher(publishers, &signer, Some(&expected.namespace))?;
    Ok(resolved == expected)
}

/// Pinned reader for SHA-256-referenced external metadata body tensors stored
/// alongside `flare.manifest` in the primary core container.
pub trait BodyStore: Send + Sync {
    fn read_body(&self, sha256: &[u8; 32], stored_nbytes: u64) -> Result<Vec<u8>>;
}

/// In-memory `BodyStore`, used to self-verify freshly signed envelopes before
/// writing the primary container and in unit tests.
#[derive(Clone, Debug, Default)]
pub struct MemoryBodyStore {
    bodies: BTreeMap<[u8; 32], Vec<u8>>,
}

impl MemoryBodyStore {
    pub fn from_entries(entries: impl IntoIterator<Item = ([u8; 32], Vec<u8>)>) -> Self {
        Self {
            bodies: entries.into_iter().collect(),
        }
    }
}

impl BodyStore for MemoryBodyStore {
    fn read_body(&self, sha256: &[u8; 32], stored_nbytes: u64) -> Result<Vec<u8>> {
        if stored_nbytes == 0 || stored_nbytes > schema::MAX_BODY as u64 {
            return Err(invalid("external metadata body length exceeds its limit"));
        }
        let bytes = self
            .bodies
            .get(sha256)
            .ok_or_else(|| invalid("missing external metadata body tensor"))?;
        if bytes.len() as u64 != stored_nbytes {
            return Err(invalid(
                "external metadata body tensor length differs from its declaration",
            ));
        }
        Ok(bytes.clone())
    }
}

/// Output of signing an envelope: the bounded `flare.manifest` bytes plus any
/// external zstd-compressed metadata body tensors referenced by SHA-256.
#[derive(Clone, Debug)]
pub struct SignedEnvelope {
    pub manifest: Vec<u8>,
    /// Deduplicated, deterministically sorted `(sha256, zstd_frame_bytes)` records
    /// written as `flare.body.<sha256>` tensors in the primary container.
    pub external_bodies: Vec<([u8; 32], Vec<u8>)>,
}

impl SignedEnvelope {
    /// Build an in-memory `BodyStore` when external body tensors are present.
    pub fn body_store(&self) -> Option<Arc<dyn BodyStore>> {
        if self.external_bodies.is_empty() {
            None
        } else {
            Some(Arc::new(MemoryBodyStore::from_entries(
                self.external_bodies.clone(),
            )))
        }
    }
}

fn validate_external_body(
    external: &wire::ExternalBody,
    what: &str,
) -> Result<([u8; 32], u64, u64)> {
    let digest: [u8; 32] = external
        .sha256
        .as_slice()
        .try_into()
        .map_err(|_| invalid(format!("malformed external {what} digest")))?;
    if external.stored_nbytes == 0
        || external.stored_nbytes > schema::MAX_BODY as u64
        || external.decoded_nbytes == 0
        || external.decoded_nbytes > schema::MAX_BODY as u64
    {
        return Err(invalid(format!("invalid external {what} length")));
    }
    Ok((digest, external.stored_nbytes, external.decoded_nbytes))
}

fn declared_body_nbytes(
    inline: &[u8],
    external: Option<&wire::ExternalBody>,
    what: &str,
) -> Result<u64> {
    match (!inline.is_empty(), external) {
        (true, Some(_)) => Err(invalid(format!(
            "malformed signed {what}: both inline and external bodies present"
        ))),
        (false, None) => Err(invalid(format!("malformed signed {what}: missing body"))),
        (true, None) => {
            if inline.len() > schema::MAX_BODY {
                return Err(invalid(format!("malformed signed {what}")));
            }
            Ok(inline.len() as u64)
        }
        (false, Some(ext)) => {
            let (_, _, decoded_nbytes) = validate_external_body(ext, what)?;
            Ok(decoded_nbytes)
        }
    }
}

fn compress_external_body(raw: &[u8], what: &str) -> Result<(wire::ExternalBody, [u8; 32], Vec<u8>)> {
    if raw.is_empty() || raw.len() > schema::MAX_BODY {
        return Err(invalid(format!("invalid {what} length for external body")));
    }
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), COMPRESSION_LEVEL)
        .map_err(|error| invalid(format!("create {what} compressor: {error}")))?;
    encoder
        .window_log(WINDOW_LOG)
        .map_err(|error| invalid(format!("set {what} compressor window: {error}")))?;
    encoder
        .set_pledged_src_size(Some(raw.len() as u64))
        .map_err(|error| invalid(format!("set {what} decoded length: {error}")))?;
    encoder
        .include_checksum(true)
        .map_err(|error| invalid(format!("enable {what} checksum: {error}")))?;
    encoder
        .include_contentsize(true)
        .map_err(|error| invalid(format!("enable {what} content size: {error}")))?;
    encoder
        .write_all(raw)
        .map_err(|error| invalid(format!("compress {what}: {error}")))?;
    let stored = encoder
        .finish()
        .map_err(|error| invalid(format!("finish {what} compression: {error}")))?;
    if stored.is_empty() || stored.len() > schema::MAX_BODY {
        return Err(invalid(format!(
            "compressed external {what} exceeds its limit"
        )));
    }
    let digest = sha256(&stored);
    let record = wire::ExternalBody {
        sha256: digest.to_vec(),
        stored_nbytes: stored.len() as u64,
        decoded_nbytes: raw.len() as u64,
    };
    Ok((record, digest, stored))
}

fn decompress_external_body(
    external: &wire::ExternalBody,
    store: Option<&dyn BodyStore>,
    what: &str,
) -> Result<Vec<u8>> {
    let (expected, stored_nbytes, decoded_nbytes) = validate_external_body(external, what)?;
    let store = store.ok_or_else(|| {
        invalid(format!(
            "external {what} requires its primary core container"
        ))
    })?;
    let stored = store.read_body(&expected, stored_nbytes)?;
    if stored.len() as u64 != stored_nbytes {
        return Err(invalid(format!(
            "external {what} stored length differs from its declaration"
        )));
    }
    if sha256(&stored) != expected {
        return Err(invalid(format!(
            "external {what} compressed bytes differ from their SHA-256 digest"
        )));
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(stored.as_slice()))
        .map_err(|error| invalid(format!("create external {what} decompressor: {error}")))?
        .single_frame();
    decoder
        .window_log_max(WINDOW_LOG)
        .map_err(|error| invalid(format!("set external {what} decoder window: {error}")))?;
    let mut decoded = vec![0u8; decoded_nbytes as usize];
    decoder
        .read_exact(&mut decoded)
        .map_err(|error| invalid(format!("decode external {what}: {error}")))?;
    let mut extra = [0u8; 1];
    if decoder
        .read(&mut extra)
        .map_err(|error| invalid(format!("finish external {what}: {error}")))?
        != 0
    {
        return Err(invalid(format!(
            "external {what} decoded length differs from its declaration"
        )));
    }
    if decoder.finish().position() != stored.len() as u64 {
        return Err(invalid(format!(
            "compressed external {what} has trailing bytes"
        )));
    }
    Ok(decoded)
}

fn resolve_body<'a>(
    inline: &'a [u8],
    external: Option<&wire::ExternalBody>,
    store: Option<&dyn BodyStore>,
    what: &str,
) -> Result<Cow<'a, [u8]>> {
    let _ = declared_body_nbytes(inline, external, what)?;
    match external {
        None => Ok(Cow::Borrowed(inline)),
        Some(ext) => decompress_external_body(ext, store, what).map(Cow::Owned),
    }
}

/// Read the exact serialized `DeploymentBody` bytes for one `SignedDeployment`,
/// supporting both inline v2 records and SHA-256-referenced external zstd records.
pub fn read_deployment_body<'a>(
    signed: &'a wire::SignedDeployment,
    bodies: Option<&dyn BodyStore>,
) -> Result<Cow<'a, [u8]>> {
    resolve_body(
        &signed.body,
        signed.external_body.as_ref(),
        bodies,
        "deployment body",
    )
}

/// Read the exact serialized `RankBody` bytes for one `SignedRank`,
/// supporting both inline v2 records and SHA-256-referenced external zstd records.
pub fn read_rank_body<'a>(
    signed: &'a wire::SignedRank,
    bodies: Option<&dyn BodyStore>,
) -> Result<Cow<'a, [u8]>> {
    resolve_body(
        &signed.body,
        signed.external_body.as_ref(),
        bodies,
        "rank body",
    )
}

/// Collect unique validated `(sha256, stored_nbytes)` external body references
/// declared in `envelope`. Rejects conflicting lengths for the same SHA-256.
pub fn external_body_refs(envelope: &wire::ProtectedCore) -> Result<Vec<([u8; 32], u64)>> {
    let mut refs: BTreeMap<[u8; 32], u64> = BTreeMap::new();
    let mut record = |ext: &wire::ExternalBody, what: &str| -> Result<()> {
        let (digest, stored_nbytes, _) = validate_external_body(ext, what)?;
        if let Some(&previous) = refs.get(&digest)
            && previous != stored_nbytes
        {
            return Err(invalid("conflicting stored lengths for external metadata body"));
        }
        refs.insert(digest, stored_nbytes);
        Ok(())
    };
    for signed in &envelope.deployments {
        if let Some(ext) = &signed.external_body {
            record(ext, "deployment body")?;
        }
    }
    for signed in &envelope.ranks {
        if let Some(ext) = &signed.external_body {
            record(ext, "rank body")?;
        }
    }
    Ok(refs.into_iter().collect())
}

/// A core whose shared body and selected deployment bodies are authenticated.
pub struct VerifiedCore {
    envelope: wire::ProtectedCore,
    bodies: Option<Arc<dyn BodyStore>>,
    core: wire::CoreBody,
    catalog: schema::Catalog,
    publisher: Publisher,
    deployment: Option<wire::DeploymentBody>,
    ranks: Vec<wire::RankBody>,
    selection: Selection,
    /// SHA-256 of the exact envelope bytes this core was verified from.
    envelope_digest: [u8; 32],
}

impl VerifiedCore {
    pub fn claim(&self) -> Claim {
        let publisher = self.core.publisher.clone().unwrap_or_default();
        Claim {
            signer: hex(&self.envelope.signer),
            core_id: self.core_id(),
            namespace: publisher.namespace,
            official_source: publisher.official_source,
            development: publisher.development,
            model_identity: self.core.model_identity.clone(),
            hardware_identity: self.core.hardware_identity.clone(),
        }
    }
    pub fn publisher(&self) -> &Publisher {
        &self.publisher
    }
    pub fn core(&self) -> &wire::CoreBody {
        &self.core
    }
    pub fn core_id(&self) -> [u8; 32] {
        let mut id = [0; 32];
        id.copy_from_slice(&self.envelope.core_id);
        id
    }
    pub fn catalog(&self) -> &schema::Catalog {
        &self.catalog
    }
    /// Verify one deployment body without its ranks. Used to resolve a requested tensor-parallel
    /// size before any rank or payload is opened.
    pub fn deployment_body(&self, index: usize) -> Result<wire::DeploymentBody> {
        let commitment = self
            .core
            .deployments
            .get(index)
            .ok_or_else(|| invalid("deployment is outside the core"))?
            .clone();
        let signed = signed_deployment_entry(&self.envelope, index)?;
        let body = read_deployment_body(signed, self.bodies.as_deref())?;
        check_commitment(&commitment.body_digest, &body, "deployment body")?;
        verify_signature(
            &self.publisher.public_key,
            &signature_message(
                &self.envelope.core_id,
                &self.envelope.signer,
                KIND_DEPLOYMENT,
                index as u32,
                0,
                &body,
            ),
            &signed.signature,
        )?;
        let decoded = wire::DeploymentBody::decode(body.as_ref())
            .map_err(|_| invalid("invalid deployment body"))?;
        let mut catalog = self.catalog.clone();
        schema::validate_deployment(&self.core, &decoded, &mut catalog)?;
        if decoded.deployment_id != commitment.deployment_id {
            return Err(invalid("deployment body disagrees with its commitment"));
        }
        Ok(decoded)
    }

    /// Promote a catalog-verified core into an authenticated deployment without
    /// re-decoding the envelope or re-hashing its bytes.
    pub fn into_deployment(self, index: usize, rank: Option<u32>) -> Result<VerifiedCore> {
        self.into_deployment_inner(index, rank, true)
    }

    /// Promote a catalog-verified core whose exact root envelope hash matches
    /// `expected_envelope` into an authenticated deployment without re-inflating
    /// compressed prepared-weight provenance catalogs already validated at install.
    pub fn into_bound_deployment(
        self,
        index: usize,
        rank: Option<u32>,
        expected_envelope: [u8; 32],
    ) -> Result<VerifiedCore> {
        if self.envelope_digest != expected_envelope {
            return Err(invalid("core envelope differs from its expected digest"));
        }
        self.into_deployment_inner(index, rank, false)
    }

    fn into_deployment_inner(
        self,
        index: usize,
        rank: Option<u32>,
        validate_compressed_weights: bool,
    ) -> Result<VerifiedCore> {
        if self.selection != Selection::Catalog {
            return Err(invalid(
                "deployment promotion requires a catalog-verified core",
            ));
        }
        let mut catalog = self.catalog;
        let (deployment, ranks) = verify_deployment_bodies(
            &self.envelope,
            self.bodies.as_deref(),
            &self.core,
            &self.publisher,
            &mut catalog,
            index,
            rank,
            validate_compressed_weights,
        )?;
        Ok(VerifiedCore {
            envelope: self.envelope,
            bodies: self.bodies,
            core: self.core,
            catalog,
            publisher: self.publisher,
            deployment: Some(deployment),
            ranks,
            selection: Selection::Deployment {
                deployment: index,
                rank,
            },
            envelope_digest: self.envelope_digest,
        })
    }

    /// Authenticate one deployment from an already decoded and verified envelope.
    pub fn verify_deployment(&self, index: usize, rank: Option<u32>) -> Result<VerifiedCore> {
        self.verify_deployment_inner(index, rank, true)
    }

    /// Authenticate one deployment from an envelope bound to `expected_envelope`
    /// without re-inflating compressed prepared-weight provenance catalogs.
    pub fn verify_bound_deployment(
        &self,
        index: usize,
        rank: Option<u32>,
        expected_envelope: [u8; 32],
    ) -> Result<VerifiedCore> {
        if self.envelope_digest != expected_envelope {
            return Err(invalid("core envelope differs from its expected digest"));
        }
        self.verify_deployment_inner(index, rank, false)
    }

    fn verify_deployment_inner(
        &self,
        index: usize,
        rank: Option<u32>,
        validate_compressed_weights: bool,
    ) -> Result<VerifiedCore> {
        if self.selection != Selection::Catalog {
            return Err(invalid(
                "deployment selection requires a catalog-verified core",
            ));
        }
        let mut catalog = self.catalog.clone();
        let (deployment, ranks) = verify_deployment_bodies(
            &self.envelope,
            self.bodies.as_deref(),
            &self.core,
            &self.publisher,
            &mut catalog,
            index,
            rank,
            validate_compressed_weights,
        )?;
        Ok(VerifiedCore {
            envelope: self.envelope.clone(),
            bodies: self.bodies.clone(),
            core: self.core.clone(),
            catalog,
            publisher: self.publisher.clone(),
            deployment: Some(deployment),
            ranks,
            selection: Selection::Deployment {
                deployment: index,
                rank,
            },
            envelope_digest: self.envelope_digest,
        })
    }

    /// The digest of the exact envelope bytes this core was verified from.
    pub fn envelope_digest(&self) -> [u8; 32] {
        self.envelope_digest
    }
    /// True when `bytes` are the envelope this core was verified from. Cache and acquisition
    /// use this to bind authenticated metadata to one primary instead of mixing cores.
    pub fn matches_envelope(&self, bytes: &[u8]) -> bool {
        sha256(bytes) == self.envelope_digest
    }
    pub fn selection(&self) -> Selection {
        self.selection
    }
    pub fn deployment_count(&self) -> usize {
        self.core.deployments.len()
    }
    pub fn deployment(&self) -> Option<&wire::DeploymentBody> {
        self.deployment.as_ref()
    }
    /// Verified rank bodies in rank order. Empty for [`Selection::Catalog`].
    pub fn ranks(&self) -> &[wire::RankBody] {
        &self.ranks
    }
    pub fn rank(&self, rank: u32) -> Option<&wire::RankBody> {
        self.ranks.iter().find(|body| body.rank == rank)
    }
    /// True when a prepared deployment and at least one rank were authenticated.
    pub fn is_executable(&self) -> bool {
        self.deployment.is_some() && !self.ranks.is_empty()
    }
    /// Number of Ed25519 body signatures verified for this selection (the shared
    /// core body, the selected deployment body when present, and each verified rank).
    pub fn signature_count(&self) -> usize {
        1 + usize::from(self.deployment.is_some()) + self.ranks.len()
    }
    /// Hash actual bytes against a signed payload digest. This is the authentication step for
    /// plaintext payloads that are not executable resources: module globals, frontend assets, and
    /// weight bytes. A signed digest without this check is not evidence about local bytes.
    pub fn verify_payload(&self, id: &[u8], bytes: &[u8]) -> Result<()> {
        let length = self.catalog.length(id)?;
        if length != bytes.len() as u64 {
            return Err(invalid("payload length differs from its signed descriptor"));
        }
        if sha256(bytes).as_slice() != id {
            return Err(invalid("payload content verification failed"));
        }
        Ok(())
    }
    /// Record the string the user applied to accept the publisher's terms. It must equal the
    /// namespace in the signed core metadata; executable access is granted only after that
    /// explicit equality check.
    pub fn authorize(self, accepted: &str) -> Result<AuthorizedCore> {
        if !self.is_executable() {
            return Err(invalid(
                "catalog-only verification cannot authorize executable access",
            ));
        }
        if accepted.is_empty() || accepted.len() > 256 || accepted.chars().any(char::is_control) {
            return Err(invalid("invalid acceptance string"));
        }
        let namespace = self
            .core
            .publisher
            .as_ref()
            .ok_or_else(|| invalid("core has no publisher metadata"))?
            .namespace
            .as_str();
        if accepted != namespace {
            return Err(invalid(
                "accepted namespace does not match the signed core namespace",
            ));
        }
        Ok(AuthorizedCore { verified: self })
    }
}

/// Authenticate the shared body and the selected deployment and rank bodies
/// from an inline `ProtectedCore` envelope.
pub fn verify(
    bytes: &[u8],
    publishers: &[Publisher],
    selection: Selection,
) -> Result<VerifiedCore> {
    verify_with_bodies(bytes, None, publishers, selection)
}

/// Authenticate a payload core's opened primary metadata, resolving any
/// external zstd-compressed body tensors from the pinned primary container.
pub fn verify_metadata(
    metadata: &super::reader::Metadata,
    publishers: &[Publisher],
    selection: Selection,
) -> Result<VerifiedCore> {
    verify_with_bodies(
        &metadata.envelope,
        Some(metadata.body_store()),
        publishers,
        selection,
    )
}

/// Authenticate the shared body and the selected deployment and rank bodies,
/// using `bodies` when signed deployment or rank bodies are stored externally.
pub fn verify_with_bodies(
    bytes: &[u8],
    bodies: Option<Arc<dyn BodyStore>>,
    publishers: &[Publisher],
    selection: Selection,
) -> Result<VerifiedCore> {
    let (envelope, envelope_digest) = if bytes.len() >= 1 << 20 {
        std::thread::scope(|scope| {
            let digest = scope.spawn(|| sha256(bytes));
            let decoded = envelope(bytes);
            let digest = digest.join().expect("envelope digest thread panicked");
            decoded.map(|envelope| (envelope, digest))
        })?
    } else {
        (envelope(bytes)?, sha256(bytes))
    };
    let unsigned = wire::CoreBody::decode(envelope.core_body.as_slice())
        .map_err(|_| invalid("invalid core body"))?;
    let expected_namespace = unsigned
        .publisher
        .as_ref()
        .map(|publisher| publisher.namespace.as_str());
    let publisher = resolve_publisher(publishers, &envelope.signer, expected_namespace)?.clone();
    verify_signature(
        &publisher.public_key,
        &signature_message(
            &envelope.core_id,
            &envelope.signer,
            KIND_CORE,
            0,
            0,
            &envelope.core_body,
        ),
        &envelope.core_signature,
    )?;
    let core = unsigned;
    let mut catalog = schema::validate_core(&core)?;
    if core.core_id.as_slice() != envelope.core_id.as_slice() {
        return Err(invalid(
            "envelope and body disagree on the core identity",
        ));
    }
    let metadata = core
        .publisher
        .as_ref()
        .ok_or_else(|| invalid("core has no publisher metadata"))?;
    if publisher.namespace != metadata.namespace || publisher.development != metadata.development {
        return Err(invalid(
            "publisher profile disagrees with the signed core identity",
        ));
    }

    let mut deployment = None;
    let mut ranks = Vec::new();
    if let Selection::Deployment {
        deployment: index,
        rank,
    } = selection
    {
        let (decoded, verified_ranks) = verify_deployment_bodies(
            &envelope,
            bodies.as_deref(),
            &core,
            &publisher,
            &mut catalog,
            index,
            rank,
            true,
        )?;
        deployment = Some(decoded);
        ranks = verified_ranks;
    }

    Ok(VerifiedCore {
        envelope,
        bodies,
        core,
        catalog,
        publisher,
        deployment,
        ranks,
        selection,
        envelope_digest,
    })
}

const MAX_RANK_AUTH_WORKERS: usize = 16;
const MAX_RANK_VALIDATE_WORKERS: usize = 8;

fn verify_deployment_bodies(
    envelope: &wire::ProtectedCore,
    bodies: Option<&dyn BodyStore>,
    core: &wire::CoreBody,
    publisher: &Publisher,
    catalog: &mut schema::Catalog,
    index: usize,
    rank: Option<u32>,
    validate_compressed_weights: bool,
) -> Result<(wire::DeploymentBody, Vec<wire::RankBody>)> {
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    let commitment = core
        .deployments
        .get(index)
        .ok_or_else(|| invalid("selected deployment is outside the core"))?
        .clone();
    let signed_dep = signed_deployment_entry(envelope, index)?;
    let body = read_deployment_body(signed_dep, bodies)?;
    check_commitment(&commitment.body_digest, &body, "deployment body")?;
    verify_signature(
        &publisher.public_key,
        &signature_message(
            &envelope.core_id,
            &envelope.signer,
            KIND_DEPLOYMENT,
            index as u32,
            0,
            &body,
        ),
        &signed_dep.signature,
    )?;
    let decoded = wire::DeploymentBody::decode(body.as_ref())
        .map_err(|_| invalid("invalid deployment body"))?;
    let count = schema::validate_deployment(core, &decoded, catalog)?;
    if decoded.deployment_id != commitment.deployment_id {
        return Err(invalid("deployment body disagrees with its commitment"));
    }
    let selected: Vec<u32> = match rank {
        Some(rank) => {
            if rank >= count {
                return Err(invalid("selected rank is outside the deployment"));
            }
            vec![rank]
        }
        None => (0..count).collect(),
    };
    // Preflight declared selected rank body sizes against the aggregate budget
    // before decompressing any external rank body tensors.
    let mut declared_selected_nbytes = 0u64;
    for &rank_id in &selected {
        let signed = signed_rank_entry(envelope, index, rank_id)?;
        let declared =
            declared_body_nbytes(&signed.body, signed.external_body.as_ref(), "rank body")?;
        declared_selected_nbytes = declared_selected_nbytes
            .checked_add(declared)
            .ok_or_else(|| invalid("selected rank metadata length overflow"))?;
        if declared_selected_nbytes > schema::MAX_SELECTED_RANK_METADATA {
            return Err(invalid(format!(
                "selected rank metadata exceeds its limit through rank {rank_id}: {declared_selected_nbytes} bytes, maximum {}",
                schema::MAX_SELECTED_RANK_METADATA
            )));
        }
    }
    let parallelism = std::thread::available_parallelism().map_or(1, |workers| workers.get());

    // Phase 1: authenticate every selected rank commitment, signature, wire body, and
    // reconstructed size bound before inflating any compressed prepared-weight catalog.
    let auth_one = |rank_id: u32| -> Result<(wire::RankBody, u64)> {
        let rank_commitment = decoded
            .ranks
            .get(rank_id as usize)
            .ok_or_else(|| invalid("selected rank is outside the deployment"))?;
        let signed = signed_rank_entry(envelope, index, rank_id)?;
        let body = read_rank_body(signed, bodies)?;
        check_commitment(&rank_commitment.body_digest, &body, "rank body")?;
        verify_signature(
            &publisher.public_key,
            &signature_message(
                &envelope.core_id,
                &envelope.signer,
                KIND_RANK,
                index as u32,
                rank_id,
                &body,
            ),
            &signed.signature,
        )?;
        let decoded_rank = wire::RankBody::decode(body.as_ref())
            .map_err(|_| invalid("invalid rank body"))?;
        if decoded_rank.rank != rank_id || decoded_rank.deployment_id != decoded.deployment_id {
            return Err(invalid("rank body disagrees with its deployment"));
        }
        let rank_nbytes =
            super::prepared_weights::reconstructed_rank_nbytes(&decoded_rank, body.len())?;
        Ok((decoded_rank, rank_nbytes))
    };

    let auth_workers = parallelism.min(MAX_RANK_AUTH_WORKERS).min(selected.len());
    let auth_results: Vec<Result<(wire::RankBody, u64)>> = if auth_workers <= 1 {
        selected.iter().copied().map(auth_one).collect()
    } else {
        let cursor = AtomicUsize::new(0);
        let slots: Mutex<Vec<Option<Result<(wire::RankBody, u64)>>>> =
            Mutex::new((0..selected.len()).map(|_| None).collect());
        std::thread::scope(|scope| {
            for _ in 0..auth_workers {
                let cursor = &cursor;
                let slots = &slots;
                let selected = &selected;
                scope.spawn(move || loop {
                    let pos = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(&rank_id) = selected.get(pos) else {
                        break;
                    };
                    let outcome = auth_one(rank_id);
                    slots.lock().expect("rank auth mutex")[pos] = Some(outcome);
                });
            }
        });
        slots
            .into_inner()
            .expect("rank auth mutex")
            .into_iter()
            .map(|slot| slot.expect("every selected rank must produce an auth result"))
            .collect()
    };

    let mut ranks = Vec::with_capacity(selected.len());
    let mut decoded_metadata_nbytes = 0u64;
    for (rank_id, outcome) in selected.iter().copied().zip(auth_results) {
        let (decoded_rank, rank_nbytes) = outcome?;
        decoded_metadata_nbytes = decoded_metadata_nbytes
            .checked_add(rank_nbytes)
            .ok_or_else(|| invalid("selected rank metadata length overflow"))?;
        if decoded_metadata_nbytes > schema::MAX_SELECTED_RANK_METADATA {
            return Err(invalid(format!(
                "selected reconstructed rank metadata exceeds its limit through rank {rank_id}: {decoded_metadata_nbytes} bytes, maximum {}",
                schema::MAX_SELECTED_RANK_METADATA
            )));
        }
        ranks.push(decoded_rank);
    }

    // Freeze the shared and deployment catalogs before validating any rank. Each rank is
    // checked against that frozen view plus its own descriptors, so an earlier rank's payload
    // catalog can never authorize a later rank's slices.
    let frozen = catalog.clone();
    let validate_one = |decoded_rank: &wire::RankBody| -> Result<BTreeSet<u64>> {
        let mut local = frozen.clone();
        let mut local_resource_ids = BTreeSet::new();
        schema::validate_rank(decoded_rank, count, &mut local, &mut local_resource_ids)?;
        if validate_compressed_weights
            && decoded_rank.compressed_prepared_weights.is_some()
            && let Some(weights) =
                super::prepared_weights::decode_compressed_catalog(decoded_rank)?
        {
            schema::validate_rank_prepared_weights(decoded_rank, &weights)?;
        }
        Ok(local_resource_ids)
    };

    let validate_workers = parallelism.min(MAX_RANK_VALIDATE_WORKERS).min(ranks.len());
    let validate_results: Vec<Result<BTreeSet<u64>>> = if validate_workers <= 1 {
        ranks.iter().map(validate_one).collect()
    } else {
        let cursor = AtomicUsize::new(0);
        let slots: Mutex<Vec<Option<Result<BTreeSet<u64>>>>> =
            Mutex::new((0..ranks.len()).map(|_| None).collect());
        std::thread::scope(|scope| {
            for _ in 0..validate_workers {
                let cursor = &cursor;
                let slots = &slots;
                let ranks = &ranks;
                scope.spawn(move || loop {
                    let pos = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(decoded_rank) = ranks.get(pos) else {
                        break;
                    };
                    let outcome = validate_one(decoded_rank);
                    slots.lock().expect("rank validate mutex")[pos] = Some(outcome);
                });
            }
        });
        slots
            .into_inner()
            .expect("rank validate mutex")
            .into_iter()
            .map(|slot| slot.expect("every selected rank must produce a validation result"))
            .collect()
    };

    let mut resource_ids = BTreeSet::new();
    for (decoded_rank, outcome) in ranks.iter().zip(validate_results) {
        for resource_id in outcome? {
            if !resource_ids.insert(resource_id) {
                return Err(invalid("duplicate executable resource id"));
            }
        }
        catalog.insert_all(&decoded_rank.payloads)?;
    }

    Ok((decoded, ranks))
}

fn signed_deployment_entry(
    envelope: &wire::ProtectedCore,
    index: usize,
) -> Result<&wire::SignedDeployment> {
    let mut found = None;
    for signed in &envelope.deployments {
        if signed.index as usize != index {
            continue;
        }
        if found.is_some() {
            return Err(invalid("duplicate signed deployment body"));
        }
        found = Some(signed);
    }
    let signed = found.ok_or_else(|| invalid("missing signed deployment body"))?;
    if signed.signature.len() != 64 {
        return Err(invalid("malformed signed deployment body"));
    }
    let _ = declared_body_nbytes(
        &signed.body,
        signed.external_body.as_ref(),
        "deployment body",
    )?;
    Ok(signed)
}

fn signed_rank_entry<'a>(
    envelope: &'a wire::ProtectedCore,
    deployment: usize,
    rank: u32,
) -> Result<&'a wire::SignedRank> {
    let mut found = None;
    for signed in &envelope.ranks {
        if signed.deployment as usize != deployment || signed.rank != rank {
            continue;
        }
        if found.is_some() {
            return Err(invalid("duplicate signed rank body"));
        }
        found = Some(signed);
    }
    let signed = found.ok_or_else(|| invalid("missing signed rank body"))?;
    if signed.signature.len() != 64 {
        return Err(invalid("malformed signed rank body"));
    }
    let _ = declared_body_nbytes(&signed.body, signed.external_body.as_ref(), "rank body")?;
    Ok(signed)
}

/// A core whose publisher terms were accepted, granting access to executable resources.
pub struct AuthorizedCore {
    verified: VerifiedCore,
}

impl AuthorizedCore {
    pub fn verified(&self) -> &VerifiedCore {
        &self.verified
    }
    pub fn verify_payload(&self, id: &[u8], bytes: &[u8]) -> Result<()> {
        self.verified.verify_payload(id, bytes)
    }
    /// Open one stored executable resource. Compressed bytes are authenticated by their signed
    /// chunk commitments before the decoder sees them.
    pub fn open_reader<R: Read>(
        &self,
        resource: &wire::ExecutableResource,
        source: R,
    ) -> Result<ResourceReader<R>> {
        let stored = resource
            .stored
            .as_ref()
            .ok_or_else(|| invalid("executable resource has no stored bytes"))?;
        if resource.chunk_nbytes as usize != CHUNK {
            return Err(invalid(
                "executable resource uses an unsupported chunk size",
            ));
        }
        open_compressed_reader(
            source,
            stored.nbytes,
            resource.decoded_nbytes,
            &resource.chunk_sha256,
        )
    }

    /// Open one complete executable resource into memory. This is only for graphs and cubins,
    /// not for bulk weights, and is bounded by [`MAX_IN_MEMORY`].
    pub fn open_resource(
        &self,
        resource: &wire::ExecutableResource,
        stored: &[u8],
    ) -> Result<Vec<u8>> {
        let slice = resource
            .stored
            .as_ref()
            .ok_or_else(|| invalid("executable resource has no stored bytes"))?;
        if slice.nbytes != stored.len() as u64 {
            return Err(invalid("executable stored length is inconsistent"));
        }
        if resource.decoded_nbytes > MAX_IN_MEMORY as u64 {
            return Err(invalid(
                "in-memory executable open is limited to graphs and cubins; use open_reader",
            ));
        }
        let mut plaintext = Vec::with_capacity(schema::size(resource.decoded_nbytes)?);
        let mut reader = self.open_reader(resource, std::io::Cursor::new(stored))?;
        reader
            .read_to_end(&mut plaintext)
            .map_err(|error| invalid(format!("read executable: {error}")))?;
        if plaintext.len() as u64 != resource.decoded_nbytes {
            return Err(invalid("executable decoded length is inconsistent"));
        }
        Ok(plaintext)
    }

    /// Stream one executable resource into `sink` with bounded memory, requiring the exact
    /// declared decoded length.
    pub fn write_plaintext<R: Read, W: Write>(
        &self,
        resource: &wire::ExecutableResource,
        source: R,
        sink: &mut W,
    ) -> Result<u64> {
        let mut reader = self.open_reader(resource, source)?;
        let copied = std::io::copy(&mut reader, sink)
            .map_err(|error| invalid(format!("write executable plaintext: {error}")))?;
        if copied != resource.decoded_nbytes {
            return Err(invalid("executable decoded length is inconsistent"));
        }
        Ok(copied)
    }
}

/// Which body a signature covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyKind {
    Core,
    Deployment(u32),
    Rank { deployment: u32, rank: u32 },
}

impl BodyKind {
    fn parts(self) -> (u32, u32, u32) {
        match self {
            BodyKind::Core => (KIND_CORE, 0, 0),
            BodyKind::Deployment(index) => (KIND_DEPLOYMENT, index, 0),
            BodyKind::Rank { deployment, rank } => (KIND_RANK, deployment, rank),
        }
    }
}

/// Sign one serialized body. The envelope carries the signer fingerprint, so the caller supplies
/// the public key the fingerprint is taken from; the private key never leaves the caller.
pub fn sign_body(
    key: &signature::Ed25519KeyPair,
    core_id: &[u8; 32],
    public_key: &[u8; 32],
    body: BodyKind,
    bytes: &[u8],
) -> Result<Vec<u8>> {
    let (kind, first, second) = body.parts();
    let signer = fingerprint(public_key);
    Ok(key
        .sign(&signature_message(
            core_id, &signer, kind, first, second, bytes,
        ))
        .as_ref()
        .to_vec())
}

/// Writer side: assemble bodies and sign them into one envelope. Resource identifiers and payload
/// identities must be assigned by the caller before this step.
pub struct EnvelopeBuilder {
    core_id: [u8; 32],
    public_key: [u8; 32],
    core_body: Vec<u8>,
    deployments: Vec<(u32, Vec<u8>)>,
    ranks: Vec<(u32, u32, Vec<u8>)>,
    inline_limit: usize,
}

impl EnvelopeBuilder {
    pub fn new(core_body: Vec<u8>, public_key: [u8; 32], core_id: [u8; 32]) -> Result<Self> {
        if core_body.len() > schema::MAX_BODY {
            return Err(invalid("core body exceeds its limit"));
        }
        Ok(Self {
            core_id,
            public_key,
            core_body,
            deployments: Vec::new(),
            ranks: Vec::new(),
            inline_limit: schema::MAX_ENVELOPE,
        })
    }

    /// Cap the inline `flare.manifest` size before spilling signed deployment
    /// and rank bodies into external SHA-256-referenced zstd tensors. Clamped
    /// to `schema::MAX_ENVELOPE`.
    pub fn with_inline_limit(mut self, limit: usize) -> Self {
        self.inline_limit = limit.min(schema::MAX_ENVELOPE);
        self
    }

    pub fn deployment(&mut self, index: u32, body: Vec<u8>) -> Result<&mut Self> {
        if body.is_empty() || body.len() > schema::MAX_BODY {
            return Err(invalid("deployment body exceeds its limit"));
        }
        self.deployments.push((index, body));
        Ok(self)
    }

    pub fn rank(&mut self, deployment: u32, rank: u32, body: Vec<u8>) -> Result<&mut Self> {
        if body.is_empty() || body.len() > schema::MAX_BODY {
            return Err(invalid("rank body exceeds its limit"));
        }
        self.ranks.push((deployment, rank, body));
        Ok(self)
    }

    /// Sign every body and serialize an inline envelope. Fails if the envelope
    /// exceeds the inline limit and requires external body tensors; callers
    /// writing a core primary should use [`Self::sign_envelope`].
    pub fn sign(self, key: &signature::Ed25519KeyPair) -> Result<Vec<u8>> {
        let signed = self.sign_envelope(key)?;
        if !signed.external_bodies.is_empty() {
            return Err(invalid(
                "core envelope exceeds its inline limit and requires external body tensors",
            ));
        }
        Ok(signed.manifest)
    }

    /// Sign every body and serialize the envelope. When the inline `ProtectedCore`
    /// would exceed the inline limit (128 MiB by default), signed deployment and
    /// rank bodies are stored as separate SHA-256-referenced zstd records while
    /// preserving the exact Ed25519 signatures over their uncompressed bytes.
    pub fn sign_envelope(self, key: &signature::Ed25519KeyPair) -> Result<SignedEnvelope> {
        let signer = fingerprint(&self.public_key);
        let sign = |body: BodyKind, bytes: &[u8]| -> Result<Vec<u8>> {
            sign_body(key, &self.core_id, &self.public_key, body, bytes)
        };
        let mut envelope = wire::ProtectedCore {
            version: schema::FORMAT_VERSION,
            core_id: self.core_id.to_vec(),
            signer: signer.to_vec(),
            core_signature: sign(BodyKind::Core, &self.core_body)?,
            core_body: self.core_body,
            deployments: self
                .deployments
                .into_iter()
                .map(|(index, body)| {
                    Ok(wire::SignedDeployment {
                        index,
                        signature: sign(BodyKind::Deployment(index), &body)?,
                        body,
                        external_body: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            ranks: self
                .ranks
                .into_iter()
                .map(|(deployment, rank, body)| {
                    Ok(wire::SignedRank {
                        deployment,
                        rank,
                        signature: sign(BodyKind::Rank { deployment, rank }, &body)?,
                        body,
                        external_body: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
        };
        if envelope.encoded_len() <= self.inline_limit {
            return Ok(SignedEnvelope {
                manifest: wire::ProtectedCore::encode_to_vec(&envelope),
                external_bodies: Vec::new(),
            });
        }
        let mut external_map: BTreeMap<[u8; 32], Vec<u8>> = BTreeMap::new();
        for signed in &mut envelope.deployments {
            let (record, digest, stored) = compress_external_body(&signed.body, "deployment body")?;
            signed.body.clear();
            signed.external_body = Some(record);
            external_map.entry(digest).or_insert(stored);
        }
        let parallelism = std::thread::available_parallelism()
            .map_or(1, |workers| workers.get())
            .min(MAX_RANK_AUTH_WORKERS)
            .min(envelope.ranks.len().max(1));
        let compressed_ranks: Vec<Result<(wire::ExternalBody, [u8; 32], Vec<u8>)>> =
            if parallelism <= 1 {
                envelope
                    .ranks
                    .iter()
                    .map(|signed| compress_external_body(&signed.body, "rank body"))
                    .collect()
            } else {
                use std::sync::{
                    Mutex,
                    atomic::{AtomicUsize, Ordering},
                };
                let cursor = AtomicUsize::new(0);
                let slots: Mutex<Vec<Option<Result<(wire::ExternalBody, [u8; 32], Vec<u8>)>>>> =
                    Mutex::new((0..envelope.ranks.len()).map(|_| None).collect());
                std::thread::scope(|scope| {
                    for _ in 0..parallelism {
                        let cursor = &cursor;
                        let slots = &slots;
                        let ranks = &envelope.ranks;
                        scope.spawn(move || loop {
                            let pos = cursor.fetch_add(1, Ordering::Relaxed);
                            let Some(signed) = ranks.get(pos) else {
                                break;
                            };
                            let outcome = compress_external_body(&signed.body, "rank body");
                            slots.lock().expect("rank compress mutex")[pos] = Some(outcome);
                        });
                    }
                });
                slots
                    .into_inner()
                    .expect("rank compress mutex")
                    .into_iter()
                    .map(|slot| slot.expect("every rank must produce a compression result"))
                    .collect()
            };
        for (signed, outcome) in envelope.ranks.iter_mut().zip(compressed_ranks) {
            let (record, digest, stored) = outcome?;
            signed.body.clear();
            signed.external_body = Some(record);
            external_map.entry(digest).or_insert(stored);
        }
        let manifest = wire::ProtectedCore::encode_to_vec(&envelope);
        if manifest.len() > schema::MAX_ENVELOPE {
            return Err(invalid("core envelope exceeds its limit"));
        }
        Ok(SignedEnvelope {
            manifest,
            external_bodies: external_map.into_iter().collect(),
        })
    }
}

/// Rebuild and sign a core envelope after updating `core` and deployment bodies,
/// preserving every rank body from `envelope` whether stored inline or in `body_store`.
pub fn sign_rewritten_envelope(
    core: &mut wire::CoreBody,
    deployments: Vec<(u32, Vec<u8>)>,
    envelope: &wire::ProtectedCore,
    body_store: Option<&dyn BodyStore>,
    public_key: [u8; 32],
    core_id: [u8; 32],
    key: &signature::Ed25519KeyPair,
) -> Result<SignedEnvelope> {
    sign_rewritten_envelope_with_limit(
        core,
        deployments,
        envelope,
        body_store,
        public_key,
        core_id,
        key,
        schema::MAX_ENVELOPE,
    )
}

pub(crate) fn sign_rewritten_envelope_with_limit(
    core: &mut wire::CoreBody,
    deployments: Vec<(u32, Vec<u8>)>,
    envelope: &wire::ProtectedCore,
    body_store: Option<&dyn BodyStore>,
    public_key: [u8; 32],
    core_id: [u8; 32],
    key: &signature::Ed25519KeyPair,
    inline_limit: usize,
) -> Result<SignedEnvelope> {
    for (index, bytes) in &deployments {
        let entry = core
            .deployments
            .get_mut(*index as usize)
            .ok_or_else(|| invalid("deployment index out of range in core body"))?;
        entry.body_digest = sha256(bytes).to_vec();
    }
    let mut builder = EnvelopeBuilder::new(core.encode_to_vec(), public_key, core_id)?
        .with_inline_limit(inline_limit);
    for (index, body) in deployments {
        builder.deployment(index, body)?;
    }
    for rank in &envelope.ranks {
        let raw = read_rank_body(rank, body_store)?;
        builder.rank(rank.deployment, rank.rank, raw.into_owned())?;
    }
    builder.sign_envelope(key)
}

/// Compression metadata for one executable resource.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedResource {
    pub stored_nbytes: u64,
    pub chunk_sha256: Vec<Vec<u8>>,
}

pub(super) fn validate_decoded(decoded_nbytes: u64) -> Result<()> {
    if decoded_nbytes == 0 || decoded_nbytes > MAX_RESOURCE_BYTES {
        return Err(invalid("invalid executable decoded length"));
    }
    Ok(())
}

fn validate_stored(stored_nbytes: u64) -> Result<u64> {
    if stored_nbytes == 0 || stored_nbytes > MAX_RESOURCE_BYTES {
        return Err(invalid("invalid executable stored length"));
    }
    let chunks = stored_nbytes.div_ceil(CHUNK as u64);
    if chunks == 0 || chunks > MAX_CHUNKS {
        return Err(invalid(
            "executable resource has too many compressed chunks",
        ));
    }
    Ok(chunks)
}

fn validate_chunks(stored_nbytes: u64, chunk_sha256: &[Vec<u8>]) -> Result<()> {
    let chunks = validate_stored(stored_nbytes)?;
    if chunk_sha256.len() as u64 != chunks || chunk_sha256.iter().any(|digest| digest.len() != 32) {
        return Err(invalid(
            "executable compressed chunk commitments are inconsistent",
        ));
    }
    Ok(())
}

/// Streams compressed bytes to `sink` and hashes each fixed-size compressed chunk.
struct ChunkHasher<'a, W: Write + ?Sized> {
    sink: &'a mut W,
    buffer: Vec<u8>,
    chunk_sha256: Vec<Vec<u8>>,
    stored_nbytes: u64,
}

impl<'a, W: Write + ?Sized> ChunkHasher<'a, W> {
    fn new(sink: &'a mut W) -> Self {
        Self {
            sink,
            buffer: Vec::with_capacity(CHUNK),
            chunk_sha256: Vec::new(),
            stored_nbytes: 0,
        }
    }

    fn flush_chunk(&mut self) -> io::Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        let nbytes = self.buffer.len() as u64;
        self.stored_nbytes = self
            .stored_nbytes
            .checked_add(nbytes)
            .ok_or_else(|| io::Error::other("compressed executable length overflow"))?;
        if self.stored_nbytes > MAX_RESOURCE_BYTES {
            return Err(io::Error::other("compressed executable exceeds its limit"));
        }
        self.chunk_sha256.push(sha256(&self.buffer).to_vec());
        self.sink
            .write_all(&self.buffer)
            .map_err(|error| io::Error::other(format!("write compressed executable: {error}")))?;
        self.buffer.clear();
        Ok(())
    }

    fn finish(mut self) -> Result<CompressedResource> {
        self.flush_chunk()
            .map_err(|error| invalid(error.to_string()))?;
        validate_chunks(self.stored_nbytes, &self.chunk_sha256)?;
        Ok(CompressedResource {
            stored_nbytes: self.stored_nbytes,
            chunk_sha256: self.chunk_sha256,
        })
    }
}

impl<W: Write + ?Sized> Write for ChunkHasher<'_, W> {
    fn write(&mut self, mut bytes: &[u8]) -> io::Result<usize> {
        let total = bytes.len();
        while !bytes.is_empty() {
            let room = CHUNK - self.buffer.len();
            let count = room.min(bytes.len());
            self.buffer.extend_from_slice(&bytes[..count]);
            bytes = &bytes[count..];
            if self.buffer.len() == CHUNK {
                self.flush_chunk()?;
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.sink.flush()
    }
}

/// Compress exactly `decoded_nbytes` bytes from `source` into one zstd frame.
pub fn compress_stream<R: Read, W: Write + ?Sized>(
    mut source: R,
    decoded_nbytes: u64,
    sink: &mut W,
) -> Result<CompressedResource> {
    validate_decoded(decoded_nbytes)?;
    let mut chunks = ChunkHasher::new(sink);
    {
        let mut encoder = zstd::stream::write::Encoder::new(&mut chunks, COMPRESSION_LEVEL)
            .map_err(|error| invalid(format!("create executable compressor: {error}")))?;
        encoder
            .set_pledged_src_size(Some(decoded_nbytes))
            .map_err(|error| invalid(format!("set executable decoded length: {error}")))?;
        encoder
            .include_checksum(true)
            .map_err(|error| invalid(format!("enable executable checksum: {error}")))?;
        encoder
            .include_contentsize(true)
            .map_err(|error| invalid(format!("enable executable content size: {error}")))?;
        encoder
            .window_log(WINDOW_LOG)
            .map_err(|error| invalid(format!("set executable window: {error}")))?;
        let mut buffer = vec![0u8; INPUT_BUFFER];
        let mut remaining = decoded_nbytes;
        while remaining > 0 {
            let count = remaining.min(buffer.len() as u64) as usize;
            source
                .read_exact(&mut buffer[..count])
                .map_err(|error| invalid(format!("read executable plaintext: {error}")))?;
            encoder
                .write_all(&buffer[..count])
                .map_err(|error| invalid(format!("write executable plaintext: {error}")))?;
            remaining -= count as u64;
        }
        encoder
            .finish()
            .map_err(|error| invalid(format!("finish executable compressor: {error}")))?;
    }
    chunks.finish()
}

/// Compress one in-memory executable resource.
pub fn compress(plaintext: &[u8]) -> Result<(Vec<u8>, CompressedResource)> {
    let mut stored = Vec::new();
    let resource = compress_stream(
        std::io::Cursor::new(plaintext),
        plaintext.len() as u64,
        &mut stored,
    )?;
    Ok((stored, resource))
}

/// A bounded, authenticated source of compressed chunks.
struct VerifiedChunkSource<R> {
    source: R,
    stored_remaining: u64,
    chunk_sha256: Vec<Vec<u8>>,
    next_chunk: usize,
    buffer: Vec<u8>,
    position: usize,
    error: Option<String>,
}

impl<R: Read> VerifiedChunkSource<R> {
    fn new(source: R, stored_nbytes: u64, chunk_sha256: Vec<Vec<u8>>) -> Self {
        Self {
            source,
            stored_remaining: stored_nbytes,
            chunk_sha256,
            next_chunk: 0,
            buffer: Vec::with_capacity(CHUNK),
            position: 0,
            error: None,
        }
    }

    fn fail(&mut self, message: &str) -> io::Error {
        self.buffer.clear();
        self.position = 0;
        if self.error.is_none() {
            self.error = Some(message.to_owned());
        }
        io::Error::new(io::ErrorKind::InvalidData, message)
    }

    fn unread(&self) -> u64 {
        (self.buffer.len() - self.position) as u64 + self.stored_remaining
    }
}

impl<R: Read> BufRead for VerifiedChunkSource<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if let Some(message) = &self.error {
            return Err(io::Error::new(io::ErrorKind::InvalidData, message.clone()));
        }
        if self.position == self.buffer.len() {
            if self.next_chunk == self.chunk_sha256.len() {
                if self.stored_remaining != 0 {
                    return Err(self.fail("executable compressed length is inconsistent"));
                }
                self.buffer.clear();
                self.position = 0;
                return Ok(&[]);
            }
            let count = self.stored_remaining.min(CHUNK as u64) as usize;
            self.buffer.resize(count, 0);
            if let Err(error) = self.source.read_exact(&mut self.buffer) {
                let message = format!("read executable compressed chunk: {error}");
                return Err(self.fail(&message));
            }
            if self.chunk_sha256[self.next_chunk].as_slice() != sha256(&self.buffer).as_slice() {
                return Err(self.fail("executable compressed chunk content verification failed"));
            }
            self.stored_remaining -= count as u64;
            self.next_chunk += 1;
            self.position = 0;
        }
        Ok(&self.buffer[self.position..])
    }

    fn consume(&mut self, amount: usize) {
        let available = self.buffer.len() - self.position;
        if amount > available {
            let _ = self.fail("executable compressed reader consumed past its chunk");
            return;
        }
        self.position += amount;
    }
}

impl<R: Read> Read for VerifiedChunkSource<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        let buffer = self.fill_buf()?;
        if buffer.is_empty() {
            return Ok(0);
        }
        let count = output.len().min(buffer.len());
        output[..count].copy_from_slice(&buffer[..count]);
        self.consume(count);
        Ok(count)
    }
}

/// Bounded zstd reader over one authenticated executable resource.
pub struct ResourceReader<R> {
    decoder: Option<zstd::stream::read::Decoder<'static, VerifiedChunkSource<R>>>,
    remaining: u64,
    finished: bool,
    error: Option<String>,
}

impl<R: Read> ResourceReader<R> {
    fn finish_frame(&mut self) -> io::Result<()> {
        let decoder = self.decoder.take().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "executable stream is closed")
        })?;
        let source = decoder.finish();
        if source.unread() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "executable compressed stream has trailing bytes",
            ));
        }
        Ok(())
    }
}

/// Open one compressed executable stream. The source is bounded by `stored_nbytes`; each
/// compressed chunk is authenticated before zstd consumes it.
pub fn open_compressed_reader<R: Read>(
    source: R,
    stored_nbytes: u64,
    decoded_nbytes: u64,
    chunk_sha256: &[Vec<u8>],
) -> Result<ResourceReader<R>> {
    validate_decoded(decoded_nbytes)?;
    validate_chunks(stored_nbytes, chunk_sha256)?;
    let verified = VerifiedChunkSource::new(source, stored_nbytes, chunk_sha256.to_vec());
    let mut decoder = zstd::stream::read::Decoder::with_buffer(verified)
        .map_err(|error| invalid(format!("create executable decompressor: {error}")))?;
    decoder = decoder.single_frame();
    decoder
        .window_log_max(WINDOW_LOG)
        .map_err(|error| invalid(format!("set executable window: {error}")))?;
    Ok(ResourceReader {
        decoder: Some(decoder),
        remaining: decoded_nbytes,
        finished: false,
        error: None,
    })
}

impl<R: Read> ResourceReader<R> {
    fn read_decoded(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.finished {
            return Ok(0);
        }
        if self.remaining == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "executable decoded length is inconsistent",
            ));
        }
        let limit = usize::try_from(self.remaining.min(output.len() as u64)).unwrap_or(usize::MAX);
        let count = self
            .decoder
            .as_mut()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "executable stream is closed")
            })?
            .read(&mut output[..limit])?;
        if count == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "executable decoded length is inconsistent",
            ));
        }
        self.remaining -= count as u64;
        if self.remaining == 0 {
            let mut extra = [0u8; 1];
            let extra_count = self
                .decoder
                .as_mut()
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "executable stream is closed")
                })?
                .read(&mut extra)?;
            if extra_count != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "executable decoded length is inconsistent",
                ));
            }
            self.finish_frame()?;
            self.finished = true;
        }
        Ok(count)
    }
}

impl<R: Read> Read for ResourceReader<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if let Some(message) = &self.error {
            return Err(io::Error::new(io::ErrorKind::InvalidData, message.clone()));
        }
        if output.is_empty() || self.finished {
            return Ok(0);
        }
        match self.read_decoded(output) {
            Ok(count) => Ok(count),
            Err(error) => {
                if self.error.is_none() {
                    self.error = Some(error.to_string());
                }
                self.decoder.take();
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::wire as runtime;
    use ring::rand::SystemRandom;
    use ring::signature::KeyPair;

    struct Fixture {
        publishers: Vec<Publisher>,
        signing_key: signature::Ed25519KeyPair,
        envelope: Vec<u8>,
        core_id: [u8; 32],
    }

    fn payload(id: u8, nbytes: u64) -> wire::PayloadDescriptor {
        wire::PayloadDescriptor {
            id: vec![id; 32],
            nbytes,
        }
    }
    fn slice(id: u8, offset: u64, nbytes: u64) -> wire::PayloadSlice {
        wire::PayloadSlice {
            payload_id: vec![id; 32],
            offset,
            nbytes,
        }
    }
    fn use_of(id: u8, nbytes: u64, role: wire::PayloadRole) -> wire::PayloadUse {
        wire::PayloadUse {
            slice: Some(slice(id, 0, nbytes)),
            role: role as i32,
        }
    }

    const FIXTURE_EXECUTABLE: &[u8] = b"fixture executable\0\0\0\0\0";

    fn fixture_executable() -> (Vec<u8>, CompressedResource) {
        compress(FIXTURE_EXECUTABLE).unwrap()
    }

    fn fixture_executable_nbytes() -> u64 {
        fixture_executable().0.len() as u64
    }

    fn rank_body(rank: u32) -> wire::RankBody {
        wire::RankBody {
            rank,
            role: 0,
            deployment_id: "sm120-tp2".into(),
            context: Some(runtime::Context::default()),
            reservations: vec![],
            allocations: vec![wire::Allocation {
                name: "weights".into(),
                nbytes: 4096,
                alignment: 4096,
                address: Some(0x1000_0000),
                memory: runtime::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![wire::Initializer {
                allocation: "weights".into(),
                destination_offset: 0,
                source: Some(use_of(
                    1,
                    fixture_executable_nbytes(),
                    wire::PayloadRole::Weights,
                )),
            }],
            strided_initializers: vec![],
            payloads: vec![],
            resources: vec![{
                let (stored, compressed) = fixture_executable();
                wire::ExecutableResource {
                    resource_id: 100 + rank as u64,
                    kind: wire::ExecutableKind::Graph as i32,
                    stored: Some(slice(1, 0, stored.len() as u64)),
                    decoded_nbytes: FIXTURE_EXECUTABLE.len() as u64,
                    chunk_nbytes: CHUNK as u32,
                    chunk_sha256: compressed.chunk_sha256,
                }
            }],
            modules: vec![],
            functions: vec![],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 0,
                node_count: 1,
                edge_count: 0,
                functions: vec![],
                min_compute_sms: 0,
                max_cluster_size: 0,
            }],
            events: vec![],
            peers: vec![],
            execution: Some(runtime::Execution::default()),
            roce: None,
            prepared_weights: None,
            compressed_prepared_weights: None,
            external_extents: vec![],
        }
    }

    fn fixture() -> Fixture {
        let rng = SystemRandom::new();
        let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let signing_key = signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = signing_key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let core_id = [5u8; 32];
        let core_body = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: core_id.to_vec(),
            model_identity: "model".into(),
            hardware_identity: "sm120".into(),
            publisher: Some(wire::PublisherMetadata {
                namespace: "example".into(),
                official_source: "https://huggingface.co/example/model".into(),
                development: false,
                license_name: "Example".into(),
                license_link: String::new(),
                ranks: 0,
            }),
            frontend: Some(runtime::FrontendSettings::default()),
            sampling_defaults: Some(runtime::DefaultSamplingParameters::default()),
            payloads: vec![payload(1, fixture_executable_nbytes())],
            assets: vec![],
            deployments: vec![wire::DeploymentCommitment {
                deployment_id: "sm120-tp2".into(),
                body_digest: vec![0; 32],
            }],
        };
        let mut body = core_body.clone();
        let ranks: Vec<(u32, Vec<u8>)> = (0..2)
            .map(|rank| (rank, wire::RankBody::encode_to_vec(&rank_body(rank))))
            .collect();
        let deployment_ranks: Vec<wire::RankCommitment> = ranks
            .iter()
            .map(|(rank, body)| wire::RankCommitment {
                rank: *rank,
                body_digest: sha256(body).to_vec(),
            })
            .collect();
        #[allow(deprecated)]
        let deployment = wire::DeploymentBody {
            deployment_id: "sm120-tp2".into(),
            architecture: vec![12, 0],
            rank_architectures: vec![],
            tensor_parallel: 2,
            contract: Some(runtime::ServingContract::default()),
            cluster: None,
            rebuild: None,
            engram: None,
            payloads: vec![payload(1, fixture_executable_nbytes())],
            ranks: deployment_ranks,
            preparation: None,
        };
        body.deployments[0].body_digest =
            sha256(&wire::DeploymentBody::encode_to_vec(&deployment)).to_vec();
        let mut builder = EnvelopeBuilder::new(
            wire::CoreBody::encode_to_vec(&body),
            public_key,
            core_id,
        )
        .unwrap();
        builder
            .deployment(0, wire::DeploymentBody::encode_to_vec(&deployment))
            .unwrap();
        for (rank, rank_body) in &ranks {
            builder.rank(0, *rank, rank_body.clone()).unwrap();
        }
        Fixture {
            publishers: vec![publisher],
            envelope: builder.sign(&signing_key).unwrap(),
            signing_key,
            core_id,
        }
    }

    #[test]
    fn claim_names_the_signer_fingerprint_and_identity() {
        let fixture = fixture();
        let claim = Claim::read(&fixture.envelope).unwrap();
        assert_eq!(
            claim.signer,
            hex(&fingerprint(&fixture.publishers[0].public_key))
        );
        assert_eq!(claim.namespace, "example");
        assert_eq!(
            claim.official_source,
            "https://huggingface.co/example/model"
        );
        assert_eq!(claim.core_id, fixture.core_id);
        assert_eq!(claim.model_identity, "model");
        assert!(!claim.development);
    }

    #[test]
    fn bound_deployment_requires_exact_root_envelope_digest() {
        let fixture = fixture();
        let catalog = verify(&fixture.envelope, &fixture.publishers, Selection::Catalog).unwrap();
        let digest = catalog.envelope_digest();
        let mut wrong = digest;
        wrong[0] ^= 1;
        assert!(catalog.verify_bound_deployment(0, None, wrong).is_err());
        let verified = catalog.into_bound_deployment(0, None, digest).unwrap();
        assert_eq!(verified.ranks().len(), 2);
        assert_eq!(verified.signature_count(), 4);
        assert_eq!(verified.envelope_digest(), digest);
    }

    #[test]
    fn signer_must_be_the_key_fingerprint_not_the_key() {
        let fixture = fixture();
        let mut decoded = envelope(&fixture.envelope).unwrap();
        decoded.signer = fixture.publishers[0].public_key.to_vec();
        let bytes = wire::ProtectedCore::encode_to_vec(&decoded);
        assert!(verify(&bytes, &fixture.publishers, Selection::Catalog).is_err());
        assert!(Claim::read(&bytes).is_ok());
    }

    #[test]
    fn publisher_profile_must_match_the_signed_identity() {
        let fixture = fixture();
        let mut other = fixture.publishers.clone();
        other[0].namespace = "someone-else".into();
        assert!(verify(&fixture.envelope, &other, Selection::Catalog).is_err());
        let mut development = fixture.publishers.clone();
        development[0].development = true;
        assert!(verify(&fixture.envelope, &development, Selection::Catalog).is_err());
    }

    #[test]
    fn catalog_selection_is_discovery_only() {
        let fixture = fixture();
        let verified = verify(&fixture.envelope, &fixture.publishers, Selection::Catalog).unwrap();
        assert!(verified.deployment().is_none());
        assert!(verified.ranks().is_empty());
        assert!(!verified.is_executable());
        assert!(verified.authorize("example").is_err());
    }

    #[test]
    fn whole_deployment_and_single_rank_selections_verify() {
        let fixture = fixture();
        let verified = verify(
            &fixture.envelope,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: Some(1),
            },
        )
        .unwrap();
        assert_eq!(verified.ranks().len(), 1);
        assert_eq!(verified.rank(1).unwrap().rank, 1);
        assert!(verified.is_executable());
        assert_eq!(verified.deployment().unwrap().deployment_id, "sm120-tp2");

        let all = verify(
            &fixture.envelope,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(all.ranks().len(), 2);
        assert_eq!(all.ranks()[0].rank, 0);
        assert_eq!(all.ranks()[1].rank, 1);
        assert_eq!(all.catalog().len(), 1);
    }

    #[test]
    fn a_single_rank_copy_needs_no_sibling_body() {
        let fixture = fixture();
        let mut decoded = envelope(&fixture.envelope).unwrap();
        decoded.ranks.retain(|signed| signed.rank == 1);
        let bytes = wire::ProtectedCore::encode_to_vec(&decoded);
        let verified = verify(
            &bytes,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: Some(1),
            },
        )
        .unwrap();
        assert_eq!(verified.ranks().len(), 1);
        assert!(
            verify(
                &bytes,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: None
                }
            )
            .is_err()
        );
    }

    #[test]
    fn corrupt_bodies_commitments_and_identity_are_rejected() {
        let fixture = fixture();
        let mut decoded = envelope(&fixture.envelope).unwrap();
        let last = decoded.core_body.len() - 1;
        decoded.core_body[last] ^= 1;
        let bytes = wire::ProtectedCore::encode_to_vec(&decoded);
        assert!(verify(&bytes, &fixture.publishers, Selection::Catalog).is_err());

        let mut decoded = envelope(&fixture.envelope).unwrap();
        decoded.deployments[0].body[0] ^= 1;
        let bytes = wire::ProtectedCore::encode_to_vec(&decoded);
        assert!(
            verify(
                &bytes,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: Some(0)
                }
            )
            .is_err()
        );

        let mut decoded = envelope(&fixture.envelope).unwrap();
        decoded.deployments.clear();
        let bytes = wire::ProtectedCore::encode_to_vec(&decoded);
        assert!(
            verify(
                &bytes,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: Some(0)
                }
            )
            .is_err()
        );
        assert!(
            verify(
                &fixture.envelope,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 3,
                    rank: Some(0)
                }
            )
            .is_err()
        );
    }

    #[test]
    fn rank_body_must_name_the_selected_deployment() {
        let fixture = fixture();
        let mut body = rank_body(0);
        body.deployment_id = "other-tp2".into();
        let bytes = wire::RankBody::encode_to_vec(&body);
        let mut core =
            wire::CoreBody::decode(envelope(&fixture.envelope).unwrap().core_body.as_slice())
                .unwrap();
        let mut decoded = envelope(&fixture.envelope).unwrap();
        let mut deployment =
            wire::DeploymentBody::decode(decoded.deployments[0].body.as_slice()).unwrap();
        deployment.ranks[0].body_digest = sha256(&bytes).to_vec();
        deployment.ranks[1].body_digest = sha256(&bytes).to_vec();
        let deployment_bytes = wire::DeploymentBody::encode_to_vec(&deployment);
        decoded.deployments[0].body = deployment_bytes.clone();
        core.deployments[0].body_digest = sha256(&deployment_bytes).to_vec();
        let public_key = fixture.publishers[0].public_key;
        let mut builder = EnvelopeBuilder::new(
            wire::CoreBody::encode_to_vec(&core),
            public_key,
            fixture.core_id,
        )
        .unwrap();
        builder.deployment(0, deployment_bytes).unwrap();
        builder.rank(0, 0, bytes.clone()).unwrap();
        builder.rank(0, 1, bytes).unwrap();
        let signed = builder.sign(&fixture.signing_key).unwrap();
        assert!(
            verify(
                &signed,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: None
                }
            )
            .is_err()
        );
    }

    #[test]
    fn a_rank_cannot_use_another_ranks_payload_descriptor() {
        let fixture = fixture();
        let mut declaring = rank_body(0);
        declaring.payloads = vec![payload(9, 32)];
        let mut borrowing = rank_body(1);
        borrowing.initializers[0]
            .source
            .as_mut()
            .unwrap()
            .slice
            .as_mut()
            .unwrap()
            .payload_id = vec![9; 32];
        let rank0 = wire::RankBody::encode_to_vec(&declaring);
        let rank1 = wire::RankBody::encode_to_vec(&borrowing);
        let mut core =
            wire::CoreBody::decode(envelope(&fixture.envelope).unwrap().core_body.as_slice())
                .unwrap();
        let decoded = envelope(&fixture.envelope).unwrap();
        let mut deployment =
            wire::DeploymentBody::decode(decoded.deployments[0].body.as_slice()).unwrap();
        deployment.ranks[0].body_digest = sha256(&rank0).to_vec();
        deployment.ranks[1].body_digest = sha256(&rank1).to_vec();
        let deployment_bytes = wire::DeploymentBody::encode_to_vec(&deployment);
        core.deployments[0].body_digest = sha256(&deployment_bytes).to_vec();
        let mut builder = EnvelopeBuilder::new(
            wire::CoreBody::encode_to_vec(&core),
            fixture.publishers[0].public_key,
            fixture.core_id,
        )
        .unwrap();
        builder.deployment(0, deployment_bytes).unwrap();
        builder.rank(0, 0, rank0).unwrap();
        builder.rank(0, 1, rank1).unwrap();
        let signed = builder.sign(&fixture.signing_key).unwrap();
        // The borrowing rank is rejected whether verified alone or alongside its sibling: rank 0
        // declaring the descriptor does not extend rank 1's authority.
        for rank in [Some(1), None] {
            assert!(
                verify(
                    &signed,
                    &fixture.publishers,
                    Selection::Deployment {
                        deployment: 0,
                        rank
                    }
                )
                .is_err(),
                "{rank:?}"
            );
        }
        // The declaring rank itself remains loadable.
        assert!(
            verify(
                &signed,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: Some(0)
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn duplicate_executable_resource_ids_across_ranks_are_rejected() {
        let fixture = fixture();
        let mut body = rank_body(1);
        body.resources[0].resource_id = 100; // same as rank 0
        let mut core =
            wire::CoreBody::decode(envelope(&fixture.envelope).unwrap().core_body.as_slice())
                .unwrap();
        let decoded = envelope(&fixture.envelope).unwrap();
        let mut deployment =
            wire::DeploymentBody::decode(decoded.deployments[0].body.as_slice()).unwrap();
        let bytes = wire::RankBody::encode_to_vec(&body);
        deployment.ranks[1].body_digest = sha256(&bytes).to_vec();
        let deployment_bytes = wire::DeploymentBody::encode_to_vec(&deployment);
        core.deployments[0].body_digest = sha256(&deployment_bytes).to_vec();
        let mut builder = EnvelopeBuilder::new(
            wire::CoreBody::encode_to_vec(&core),
            fixture.publishers[0].public_key,
            fixture.core_id,
        )
        .unwrap();
        builder.deployment(0, deployment_bytes).unwrap();
        builder
            .rank(0, 0, wire::RankBody::encode_to_vec(&rank_body(0)))
            .unwrap();
        builder.rank(0, 1, bytes).unwrap();
        let signed = builder.sign(&fixture.signing_key).unwrap();
        assert!(
            verify(
                &signed,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: None
                }
            )
            .is_err()
        );
        assert!(
            verify(
                &signed,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: Some(0)
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn plaintext_payloads_are_authenticated_by_reading_their_bytes() {
        let fixture = fixture();
        let mut verified = verify(
            &fixture.envelope,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: Some(0),
            },
        )
        .unwrap();
        let bytes = [3u8; 32];
        let digest = sha256(&bytes);
        // A digest the signed catalog does not describe is not authenticated by presenting it.
        assert!(verified.verify_payload(&digest, &bytes).is_err());
        // A signed descriptor authenticates exactly its length and those bytes.
        verified
            .catalog
            .insert(&wire::PayloadDescriptor {
                id: digest.to_vec(),
                nbytes: 32,
            })
            .unwrap();
        assert!(verified.verify_payload(&digest, &bytes).is_ok());
        assert!(verified.verify_payload(&digest, &bytes[..31]).is_err());
        assert!(verified.verify_payload(&digest, &[0u8; 32]).is_err());
        assert!(verified.verify_payload(&vec![1u8; 32], &bytes).is_err());
    }

    fn read_stored(
        stored: &[u8],
        decoded_nbytes: u64,
        chunk_sha256: &[Vec<u8>],
    ) -> io::Result<Vec<u8>> {
        let mut reader = open_compressed_reader(
            std::io::Cursor::new(stored),
            stored.len() as u64,
            decoded_nbytes,
            chunk_sha256,
        )
        .map_err(io::Error::other)?;
        let mut plaintext = Vec::new();
        reader.read_to_end(&mut plaintext)?;
        Ok(plaintext)
    }

    fn pseudo_random(len: usize) -> Vec<u8> {
        let mut state = 0x9e37_79b9u32;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    #[test]
    fn zstd_round_trip_streams_one_bounded_frame() {
        let plaintext = pseudo_random(CHUNK + 37);
        let (stored, compressed) = compress(&plaintext).unwrap();
        assert_eq!(compressed.stored_nbytes, stored.len() as u64);
        assert!(!compressed.chunk_sha256.is_empty());
        assert_eq!(
            compressed.chunk_sha256.len() as u64,
            stored.len().div_ceil(CHUNK) as u64
        );
        for (chunk, digest) in stored.chunks(CHUNK).zip(&compressed.chunk_sha256) {
            assert_eq!(digest.as_slice(), sha256(chunk).as_slice());
        }
        assert_eq!(
            read_stored(&stored, plaintext.len() as u64, &compressed.chunk_sha256).unwrap(),
            plaintext
        );

        let mut streamed = Vec::new();
        let streamed_resource = compress_stream(
            std::io::Cursor::new(plaintext.clone()),
            plaintext.len() as u64,
            &mut streamed,
        )
        .unwrap();
        assert_eq!(streamed, stored);
        assert_eq!(streamed_resource, compressed);
    }

    #[test]
    fn short_input_and_empty_resources_are_rejected() {
        assert!(compress(&[]).is_err());
        let mut sink = Vec::new();
        assert!(compress_stream(std::io::Cursor::new(b"abc"), 4, &mut sink).is_err());
        assert!(open_compressed_reader(std::io::Cursor::new([]), 0, 1, &[]).is_err());
        assert!(
            open_compressed_reader(std::io::Cursor::new([0u8; 1]), 1, 0, &[vec![0; 32]]).is_err()
        );
    }

    #[test]
    fn truncated_extra_frames_and_trailing_bytes_are_rejected() {
        let (stored, resource) = compress(b"one authenticated zstd frame").unwrap();
        let decoded = b"one authenticated zstd frame".len() as u64;

        let truncated = &stored[..stored.len() - 1];
        let hashes = vec![sha256(truncated).to_vec()];
        assert!(read_stored(truncated, decoded, &hashes).is_err());

        let mut trailing = stored.clone();
        trailing.push(0x5a);
        let hashes = vec![sha256(&trailing[..CHUNK.min(trailing.len())]).to_vec()];
        assert!(read_stored(&trailing, decoded, &hashes).is_err());

        let mut extra_frame = stored.clone();
        extra_frame.extend_from_slice(&stored);
        let hashes = extra_frame
            .chunks(CHUNK)
            .map(|chunk| sha256(chunk).to_vec())
            .collect::<Vec<_>>();
        assert!(read_stored(&extra_frame, decoded, &hashes).is_err());
        let _ = resource;
    }

    #[test]
    fn take_through_decoded_length_rejects_trailing_and_extra_frames() {
        let plaintext = b"archive consumer frame";
        let (stored, compressed) = compress(plaintext).unwrap();
        let decoded = plaintext.len() as u64;

        let valid_reader = open_compressed_reader(
            std::io::Cursor::new(&stored),
            stored.len() as u64,
            decoded,
            &compressed.chunk_sha256,
        )
        .unwrap();
        let mut valid = valid_reader.take(decoded);
        let mut output = vec![0u8; decoded as usize];
        valid.read_exact(&mut output).unwrap();
        assert_eq!(output, plaintext);
        assert_eq!(valid.read(&mut [0u8; 1]).unwrap(), 0);

        let mut trailing = stored.clone();
        trailing.push(0x5a);
        let trailing_hashes = trailing
            .chunks(CHUNK)
            .map(|chunk| sha256(chunk).to_vec())
            .collect::<Vec<_>>();
        let trailing_reader = open_compressed_reader(
            std::io::Cursor::new(&trailing),
            trailing.len() as u64,
            decoded,
            &trailing_hashes,
        )
        .unwrap();
        let mut trailing_take = trailing_reader.take(decoded);
        let mut output = vec![0u8; decoded as usize];
        assert!(trailing_take.read_exact(&mut output).is_err());
        assert!(trailing_take.read(&mut [0u8; 1]).is_err());

        let mut extra = stored.clone();
        extra.extend_from_slice(&stored);
        let extra_hashes = extra
            .chunks(CHUNK)
            .map(|chunk| sha256(chunk).to_vec())
            .collect::<Vec<_>>();
        let extra_reader = open_compressed_reader(
            std::io::Cursor::new(&extra),
            extra.len() as u64,
            decoded,
            &extra_hashes,
        )
        .unwrap();
        let mut extra_take = extra_reader.take(decoded);
        let mut output = vec![0u8; decoded as usize];
        assert!(extra_take.read_exact(&mut output).is_err());
        assert!(extra_take.read(&mut [0u8; 1]).is_err());
    }

    #[test]
    fn decoded_length_must_match_the_signed_value() {
        let plaintext = b"decoded length";
        let (stored, resource) = compress(plaintext).unwrap();
        assert!(read_stored(&stored, plaintext.len() as u64 + 1, &resource.chunk_sha256).is_err());
        assert!(read_stored(&stored, plaintext.len() as u64 - 1, &resource.chunk_sha256).is_err());
    }

    #[test]
    fn compressed_chunks_are_authenticated_before_decoding() {
        let (stored, resource) = compress(b"chunk authentication").unwrap();
        let mut corrupted = stored.clone();
        corrupted[0] ^= 1;
        let error = read_stored(&corrupted, 20, &resource.chunk_sha256).unwrap_err();
        assert!(error.to_string().contains("chunk"), "{error}");
    }

    #[test]
    fn authenticated_source_errors_are_terminal() {
        let plaintext = b"terminal source";
        let (stored, compressed) = compress(plaintext).unwrap();
        let mut corrupted = stored.clone();
        corrupted[0] ^= 1;
        let mut reader = open_compressed_reader(
            std::io::Cursor::new(&corrupted),
            corrupted.len() as u64,
            plaintext.len() as u64,
            &compressed.chunk_sha256,
        )
        .unwrap();
        let mut output = [0u8; 32];
        assert!(reader.read(&mut output).is_err());
        assert_eq!(output, [0u8; 32]);
        assert!(reader.read(&mut output).is_err());

        let mut reader = open_compressed_reader(
            std::io::Cursor::new(&stored[..stored.len() - 1]),
            stored.len() as u64,
            plaintext.len() as u64,
            &compressed.chunk_sha256,
        )
        .unwrap();
        assert!(reader.read(&mut output).is_err());
        assert_eq!(output, [0u8; 32]);
        assert!(reader.read(&mut output).is_err());
    }

    #[test]
    fn later_compressed_chunks_are_authenticated_before_decode() {
        let plaintext = pseudo_random(CHUNK * 2 + 17);
        let (stored, compressed) = compress(&plaintext).unwrap();
        assert!(compressed.chunk_sha256.len() >= 2);
        let mut corrupted = stored.clone();
        corrupted[CHUNK] ^= 1;
        let mut reader = open_compressed_reader(
            std::io::Cursor::new(&corrupted),
            corrupted.len() as u64,
            plaintext.len() as u64,
            &compressed.chunk_sha256,
        )
        .unwrap();
        let mut output = Vec::new();
        assert!(reader.read_to_end(&mut output).is_err());
        let mut output = [0u8; 16];
        assert!(reader.read(&mut output).is_err());
    }

    #[test]
    fn zstd_checksum_corruption_is_rejected() {
        let plaintext = pseudo_random(1024);
        let (stored, _resource) = compress(&plaintext).unwrap();
        let mut corrupted = stored.clone();
        let index = corrupted.len() - 2;
        corrupted[index] ^= 1;
        let hashes = corrupted
            .chunks(CHUNK)
            .map(|chunk| sha256(chunk).to_vec())
            .collect::<Vec<_>>();
        assert!(read_stored(&corrupted, plaintext.len() as u64, &hashes).is_err());
    }

    #[test]
    fn compressed_metadata_bounds_are_checked() {
        let (stored, resource) = compress(b"metadata").unwrap();
        assert!(
            open_compressed_reader(
                std::io::Cursor::new(&stored),
                stored.len() as u64,
                8,
                &resource.chunk_sha256[..resource.chunk_sha256.len() - 1],
            )
            .is_err()
        );
        assert!(
            open_compressed_reader(
                std::io::Cursor::new(&stored),
                stored.len() as u64,
                8,
                &vec![vec![0; 31]],
            )
            .is_err()
        );
        assert!(
            open_compressed_reader(
                std::io::Cursor::new(&stored),
                MAX_RESOURCE_BYTES + 1,
                8,
                &resource.chunk_sha256,
            )
            .is_err()
        );
        assert!(
            open_compressed_reader(
                std::io::Cursor::new(&stored),
                stored.len() as u64,
                MAX_RESOURCE_BYTES + 1,
                &resource.chunk_sha256,
            )
            .is_err()
        );
    }

    #[test]
    fn decoder_rejects_frames_above_the_window_cap() {
        let plaintext = pseudo_random(CHUNK * 2 + 1);
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), COMPRESSION_LEVEL).unwrap();
        encoder
            .set_pledged_src_size(Some(plaintext.len() as u64))
            .unwrap();
        encoder.include_checksum(true).unwrap();
        encoder.include_contentsize(true).unwrap();
        encoder.window_log(WINDOW_LOG + 1).unwrap();
        encoder.write_all(&plaintext).unwrap();
        let stored = encoder.finish().unwrap();
        let hashes = stored
            .chunks(CHUNK)
            .map(|chunk| sha256(chunk).to_vec())
            .collect::<Vec<_>>();
        let mut reader = open_compressed_reader(
            std::io::Cursor::new(&stored),
            stored.len() as u64,
            plaintext.len() as u64,
            &hashes,
        )
        .unwrap();
        let mut output = Vec::new();
        assert!(reader.read_to_end(&mut output).is_err());
    }

    #[test]
    fn authorized_core_opens_the_zstd_resource() {
        let fixture = fixture();
        let verified = |accepted: &str| {
            verify(
                &fixture.envelope,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: Some(0),
                },
            )
            .unwrap()
            .authorize(accepted)
        };
        assert!(verified("other").is_err());
        let authorized = verified("example").unwrap();
        let plaintext = b"authorized executable";
        let (stored, compressed) = compress(plaintext).unwrap();
        let resource = wire::ExecutableResource {
            resource_id: 7,
            kind: wire::ExecutableKind::Cubin as i32,
            stored: Some(slice(1, 0, stored.len() as u64)),
            decoded_nbytes: plaintext.len() as u64,
            chunk_nbytes: CHUNK as u32,
            chunk_sha256: compressed.chunk_sha256.clone(),
        };
        assert_eq!(
            authorized.open_resource(&resource, &stored).unwrap(),
            plaintext
        );
        let mut streamed = Vec::new();
        authorized
            .write_plaintext(&resource, std::io::Cursor::new(&stored), &mut streamed)
            .unwrap();
        assert_eq!(streamed, plaintext);

        let mut reader = authorized
            .open_reader(&resource, std::io::Cursor::new(&stored))
            .unwrap();
        let mut read = Vec::new();
        reader.read_to_end(&mut read).unwrap();
        assert_eq!(read, plaintext);

        let mut wrong = resource.clone();
        wrong.decoded_nbytes += 1;
        assert!(authorized.open_resource(&wrong, &stored).is_err());
        let mut wrong_chunk = resource.clone();
        wrong_chunk.chunk_nbytes = (CHUNK - 1) as u32;
        assert!(authorized.open_resource(&wrong_chunk, &stored).is_err());
        let mut bad_chunk = stored.clone();
        bad_chunk[0] ^= 1;
        assert!(authorized.open_resource(&resource, &bad_chunk).is_err());
    }

    #[test]
    fn verify_rejects_conflicting_duplicate_publisher_profiles() {
        let fixture = fixture();
        let original = fixture.publishers[0].clone();
        let mut renamed = original.clone();
        renamed.name = "Other Display Name".into();
        let error = verify(
            &fixture.envelope,
            &[original.clone(), renamed],
            Selection::Catalog,
        )
        .err()
        .expect("conflicting display name must be rejected");
        assert!(
            error
                .to_string()
                .contains("conflicting publisher profiles for the signing key"),
            "{error}"
        );

        assert!(verify(&fixture.envelope, &[original.clone(), original], Selection::Catalog).is_ok());
    }

    #[test]
    fn external_body_spills_and_round_trips_through_container_conversion_and_cache() {
        let fixture = fixture();
        let inline_env = envelope(&fixture.envelope).unwrap();
        let mut builder = EnvelopeBuilder::new(
            inline_env.core_body.clone(),
            fixture.publishers[0].public_key,
            fixture.core_id,
        )
        .unwrap()
        .with_inline_limit(1);
        for dep in &inline_env.deployments {
            builder.deployment(dep.index, dep.body.clone()).unwrap();
        }
        for rank in &inline_env.ranks {
            builder
                .rank(rank.deployment, rank.rank, rank.body.clone())
                .unwrap();
        }
        let signed = builder.sign_envelope(&fixture.signing_key).unwrap();
        assert!(!signed.external_bodies.is_empty());
        assert!(signed.manifest.len() <= schema::MAX_ENVELOPE);
        let spilled_env = envelope(&signed.manifest).unwrap();
        assert!(
            spilled_env
                .deployments
                .iter()
                .all(|d| d.body.is_empty() && d.external_body.is_some())
        );
        assert!(
            spilled_env
                .ranks
                .iter()
                .all(|r| r.body.is_empty() && r.external_body.is_some())
        );

        // Claim::read and Selection::Catalog work without external bodies.
        let claim = Claim::read(&signed.manifest).unwrap();
        assert_eq!(claim.namespace, "example");
        assert!(verify(&signed.manifest, &fixture.publishers, Selection::Catalog).is_ok());
        assert!(
            verify(
                &signed.manifest,
                &fixture.publishers,
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .is_err(),
            "external bodies must fail without a BodyStore"
        );

        // Full verification with BodyStore works through catalog promotion and single-rank selection.
        let catalog = verify_with_bodies(
            &signed.manifest,
            signed.body_store(),
            &fixture.publishers,
            Selection::Catalog,
        )
        .unwrap();
        let dep = catalog.deployment_body(0).unwrap();
        assert_eq!(dep.deployment_id, "sm120-tp2");
        let full = catalog.into_deployment(0, None).unwrap();
        assert_eq!(full.ranks().len(), 2);
        let auth = full.authorize("example").unwrap();
        assert_eq!(auth.verified().signature_count(), 4);

        let rank1_only = verify_with_bodies(
            &signed.manifest,
            signed.body_store(),
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: Some(1),
            },
        )
        .unwrap();
        assert_eq!(rank1_only.ranks().len(), 1);
        assert_eq!(rank1_only.ranks()[0].rank, 1);

        // Write a real primary container with external body tensors and verify through Metadata::open.
        let dir = std::env::temp_dir().join(format!(
            "flare-external-body-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let primary_path = dir.join("model.safetensors");
        let locations = wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![],
            available_deployments: vec!["sm120-tp2".into()],
            external_repositories: vec![],
        }
        .encode_to_vec();
        {
            let file = std::fs::File::create(&primary_path).unwrap();
            let mut writer =
                crate::core::container::Writer::new(file, crate::core::container::PAYLOAD_FORMAT)
                    .unwrap();
            writer
                .add(
                    crate::core::reader::MANIFEST,
                    signed.manifest.len() as u64,
                    crate::core::container::Source::Bytes(signed.manifest.clone()),
                )
                .unwrap();
            writer
                .add(
                    crate::core::reader::LOCATIONS,
                    locations.len() as u64,
                    crate::core::container::Source::Bytes(locations),
                )
                .unwrap();
            for (digest, bytes) in &signed.external_bodies {
                let name = crate::core::reader::external_body_tensor(digest);
                writer
                    .add(
                        &name,
                        bytes.len() as u64,
                        crate::core::container::Source::Bytes(bytes.clone()),
                    )
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        let metadata = crate::core::reader::Metadata::open(&primary_path).unwrap();
        let verified = verify_metadata(
            &metadata,
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(verified.ranks().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn external_body_rejects_tampering_dual_body_trailing_bytes_and_over_budget() {
        let fixture = fixture();
        let inline_env = envelope(&fixture.envelope).unwrap();
        let mut builder = EnvelopeBuilder::new(
            inline_env.core_body.clone(),
            fixture.publishers[0].public_key,
            fixture.core_id,
        )
        .unwrap()
        .with_inline_limit(1);
        for dep in &inline_env.deployments {
            builder.deployment(dep.index, dep.body.clone()).unwrap();
        }
        for rank in &inline_env.ranks {
            builder
                .rank(rank.deployment, rank.rank, rank.body.clone())
                .unwrap();
        }
        let signed = builder.sign_envelope(&fixture.signing_key).unwrap();
        let sel = Selection::Deployment {
            deployment: 0,
            rank: None,
        };

        // 1. Tampered external body bytes (SHA-256 mismatch before decompression).
        let mut bad_entries = signed.external_bodies.clone();
        bad_entries[0].1[0] ^= 0xff;
        let bad_store: Arc<dyn BodyStore> = Arc::new(MemoryBodyStore::from_entries(bad_entries));
        let err = verify_with_bodies(&signed.manifest, Some(bad_store), &fixture.publishers, sel)
            .err()
            .unwrap();
        assert!(err.to_string().contains("SHA-256"), "{err}");

        // 2. Trailing bytes appended to zstd frame (with updated digest/stored_nbytes).
        let mut env_trailing = envelope(&signed.manifest).unwrap();
        let rank_ext = env_trailing.ranks[0].external_body.as_mut().unwrap();
        let orig_sha: [u8; 32] = rank_ext.sha256.as_slice().try_into().unwrap();
        let mut trailing_bytes = signed
            .external_bodies
            .iter()
            .find(|(d, _)| *d == orig_sha)
            .unwrap()
            .1
            .clone();
        trailing_bytes.push(0x42);
        let trailing_sha = sha256(&trailing_bytes);
        rank_ext.sha256 = trailing_sha.to_vec();
        rank_ext.stored_nbytes = trailing_bytes.len() as u64;
        let mut trailing_entries = signed.external_bodies.clone();
        trailing_entries.push((trailing_sha, trailing_bytes));
        let trailing_store: Arc<dyn BodyStore> =
            Arc::new(MemoryBodyStore::from_entries(trailing_entries));
        let err = verify_with_bodies(
            &env_trailing.encode_to_vec(),
            Some(trailing_store),
            &fixture.publishers,
            sel,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("trailing bytes"), "{err}");

        // 3. Dual inline + external body rejected.
        let mut env_dual = envelope(&signed.manifest).unwrap();
        env_dual.ranks[0].body = inline_env.ranks[0].body.clone();
        let err = verify_with_bodies(
            &env_dual.encode_to_vec(),
            signed.body_store(),
            &fixture.publishers,
            sel,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("both inline and external"), "{err}");

        // 4. Empty body without external_body rejected.
        let mut env_missing = envelope(&signed.manifest).unwrap();
        env_missing.ranks[0].external_body = None;
        let err = verify_with_bodies(
            &env_missing.encode_to_vec(),
            signed.body_store(),
            &fixture.publishers,
            sel,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("missing body"), "{err}");

        // 5. Aggregate decoded_nbytes > MAX_SELECTED_RANK_METADATA rejected before reading rank bodies.
        struct RejectRankReads {
            dep_digest: [u8; 32],
            dep_bytes: Vec<u8>,
        }
        impl BodyStore for RejectRankReads {
            fn read_body(&self, sha256: &[u8; 32], _stored_nbytes: u64) -> Result<Vec<u8>> {
                if *sha256 == self.dep_digest {
                    return Ok(self.dep_bytes.clone());
                }
                panic!("rank body must not be read when declared aggregate exceeds 1 GiB");
            }
        }
        let mut big_env = envelope(&signed.manifest).unwrap();
        // Create 9 ranks each claiming 128 MiB decoded (= 1152 MiB > 1 GiB) in a deployment.
        let mut big_dep = wire::DeploymentBody::decode(inline_env.deployments[0].body.as_slice()).unwrap();
        big_dep.tensor_parallel = 9;
        big_dep.ranks = (0..9)
            .map(|r| wire::RankCommitment {
                rank: r,
                body_digest: vec![r as u8; 32],
            })
            .collect();
        let big_dep_raw = big_dep.encode_to_vec();
        let (big_dep_ext, big_dep_sha, big_dep_stored) =
            compress_external_body(&big_dep_raw, "deployment body").unwrap();
        let mut big_core = wire::CoreBody::decode(inline_env.core_body.as_slice()).unwrap();
        big_core.deployments[0].body_digest = sha256(&big_dep_raw).to_vec();
        let big_core_raw = big_core.encode_to_vec();
        big_env.core_signature = sign_body(
            &fixture.signing_key,
            &fixture.core_id,
            &fixture.publishers[0].public_key,
            BodyKind::Core,
            &big_core_raw,
        )
        .unwrap();
        big_env.core_body = big_core_raw;
        big_env.deployments[0].signature = sign_body(
            &fixture.signing_key,
            &fixture.core_id,
            &fixture.publishers[0].public_key,
            BodyKind::Deployment(0),
            &big_dep_raw,
        )
        .unwrap();
        big_env.deployments[0].body.clear();
        big_env.deployments[0].external_body = Some(big_dep_ext);
        big_env.ranks = (0..9)
            .map(|r| wire::SignedRank {
                deployment: 0,
                rank: r,
                body: Vec::new(),
                signature: vec![0u8; 64],
                external_body: Some(wire::ExternalBody {
                    sha256: vec![r as u8; 32],
                    stored_nbytes: 64,
                    decoded_nbytes: schema::MAX_BODY as u64,
                }),
            })
            .collect();
        let store: Arc<dyn BodyStore> = Arc::new(RejectRankReads {
            dep_digest: big_dep_sha,
            dep_bytes: big_dep_stored,
        });
        let err = verify_with_bodies(
            &big_env.encode_to_vec(),
            Some(store),
            &fixture.publishers,
            sel,
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("exceeds its limit"), "{err}");
    }

    #[test]
    fn external_body_supports_aggregate_rank_metadata_above_128_mib_under_default_limit() {
        let fixture = fixture();
        let inline_env = envelope(&fixture.envelope).unwrap();
        let mut core = wire::CoreBody::decode(inline_env.core_body.as_slice()).unwrap();
        let mut dep =
            wire::DeploymentBody::decode(inline_env.deployments[0].body.as_slice()).unwrap();
        let base_rank = wire::RankBody::decode(inline_env.ranks[0].body.as_slice()).unwrap();

        // Build 3 ranks each ~46 MiB serialized (~138 MiB total > 128 MiB MAX_ENVELOPE,
        // each well under 128 MiB MAX_BODY and total under 1 GiB MAX_SELECTED_RANK_METADATA).
        let rank_count = 3u32;
        let large_symbol = "k".repeat(46 << 20);
        let mut rank_bytes = Vec::with_capacity(rank_count as usize);
        dep.tensor_parallel = rank_count;
        dep.ranks.clear();
        let (cubin_stored, cubin_compressed) = fixture_executable();
        for r in 0..rank_count {
            let mut body = base_rank.clone();
            body.rank = r;
            body.resources[0].resource_id = 100 + r as u64 * 16;
            body.resources.push(wire::ExecutableResource {
                resource_id: 100 + r as u64 * 16 + 1,
                kind: wire::ExecutableKind::Cubin as i32,
                stored: Some(slice(1, 0, cubin_stored.len() as u64)),
                decoded_nbytes: FIXTURE_EXECUTABLE.len() as u64,
                chunk_nbytes: CHUNK as u32,
                chunk_sha256: cubin_compressed.chunk_sha256.clone(),
            });
            body.modules.push(wire::Module {
                name: "m0".into(),
                cubin: 1,
                globals: vec![],
            });
            body.functions.push(wire::Function {
                module: "m0".into(),
                symbol: format!("sym_{r}_{large_symbol}"),
                parameter_sizes: vec![],
                attributes: vec![],
            });
            let encoded = body.encode_to_vec();
            assert!(encoded.len() > 45 << 20);
            assert!(encoded.len() < schema::MAX_BODY);
            dep.ranks.push(wire::RankCommitment {
                rank: r,
                body_digest: sha256(&encoded).to_vec(),
            });
            rank_bytes.push((r, encoded));
        }
        let dep_bytes = dep.encode_to_vec();
        core.deployments[0].body_digest = sha256(&dep_bytes).to_vec();
        let core_bytes = core.encode_to_vec();

        // Use the production default inline limit (MAX_ENVELOPE = 128 MiB).
        let mut builder =
            EnvelopeBuilder::new(core_bytes, fixture.publishers[0].public_key, fixture.core_id)
                .unwrap();
        builder.deployment(0, dep_bytes).unwrap();
        for (r, bytes) in rank_bytes {
            builder.rank(0, r, bytes).unwrap();
        }
        let signed = builder.sign_envelope(&fixture.signing_key).unwrap();
        assert!(
            signed.manifest.len() < 1 << 20,
            "manifest should stay compact after spilling, got {} bytes",
            signed.manifest.len()
        );
        assert_eq!(signed.external_bodies.len(), 1 + rank_count as usize);

        let verified = verify_with_bodies(
            &signed.manifest,
            signed.body_store(),
            &fixture.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(verified.ranks().len(), rank_count as usize);
    }
}
