/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use flare_selene::{CacheGeometry, Plane, offload::KvCompression};

use super::protocol::{
    BufferSpec, StageChannel, StageSummary, TAG_HELLO_CLIENT, TAG_HELLO_SERVER, TAG_STEP_OK,
    TAG_STEP_REQ, decode_and_validate_step_header, decode_migrate_kv_request,
};
use super::*;
use crate::execution::{
    ABI_VERSION, BufferDescriptor, BufferReadback, COMPLETION_METADATA_FIELDS, CompletionRecord,
    Dtype, ExecutionManifest, ExecutionTiming, FrameCompletion, GraphDescriptor, GraphKind,
    InputBinding, OutputReadback, SamplingMode, TokenVector, Upload,
};

const MAX_ACTIVE: usize = 4;
const COMPLETION_TOKEN_CAP: usize = 8;
const TEST_SECRET_HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const OTHER_SECRET_HEX: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

// Graph indices in `pipeline_manifests()`.
const G_INIT: usize = 0;
const G_RESTORE: usize = 1;
const G_SNAPSHOT: usize = 2;
const G_VISION: usize = 3;
const G_PREFILL: usize = 4;
const G_TERMINAL_PREFILL: usize = 5;
const G_RESUME: usize = 6;
const G_DECODE: usize = 7;

fn test_secret() -> StageSecret {
    StageSecret::parse_hex(TEST_SECRET_HEX.as_bytes()).unwrap()
}

fn other_secret() -> StageSecret {
    StageSecret::parse_hex(OTHER_SECRET_HEX.as_bytes()).unwrap()
}

fn test_metadata(identity: &str, device_pages: Option<u32>) -> StageMetadata {
    StageMetadata {
        identity: Some(identity.to_owned()),
        max_sequence_tokens: Some(4096),
        device_pages,
        device_pages_authoritative: true,
    }
}

fn test_cache_geometry(page_tokens: u64, page_capacity: u64) -> CacheGeometry {
    CacheGeometry {
        page_tokens,
        page_capacity,
        row_capacity: 8,
        row: Plane {
            name: "state_rows".into(),
            address: 0x1_0000_0000,
            unit_bytes: 4096,
        },
        planes: vec![Plane {
            name: "kv_k".into(),
            address: 0x2_0000_0000,
            unit_bytes: 4096,
        }],
        snapshot_pages: vec![0..2, 2..4],
        codec_fields: vec![],
        placement: KvCompression::Off,
    }
}

/// Build a valid, aligned pair of upstream (Stage A) and downstream (Stage B) manifests covering
/// Init, Restore, Snapshot, Vision (large upload), Prefill (large boundary), TerminalPrefill,
/// Resume, and Decode.
fn pipeline_manifests(
    prefill_cols: usize,
    decode_cols: usize,
    vision_bytes: usize,
    cache: Option<CacheGeometry>,
) -> (ExecutionManifest, ExecutionManifest) {
    let build = |role: StageRole| {
        let fields = COMPLETION_METADATA_FIELDS + COMPLETION_TOKEN_CAP;
        let request_cap = MAX_ACTIVE.next_power_of_two();
        let mut next_dev_addr = 0x1000_0000usize;
        let mut alloc_dev = |nbytes: usize| -> usize {
            let aligned = (next_dev_addr + 255) & !255;
            next_dev_addr = aligned + nbytes.max(256);
            aligned
        };

        let mut next_host_off = 0usize;
        let mut alloc_host = |nbytes: usize, align: usize| -> usize {
            let aligned = (next_host_off + align - 1) & !(align - 1);
            next_host_off = aligned + nbytes;
            aligned
        };

        let mut buffers = vec![
            BufferDescriptor {
                name: "frame_index".into(),
                address: alloc_dev(4),
                nbytes: 4,
                dtype: Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "submission_sequence".into(),
                address: alloc_dev(8),
                nbytes: 8,
                dtype: Dtype::Int64,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "completion_records".into(),
                address: alloc_dev(2 * request_cap * fields * 8),
                nbytes: 2 * request_cap * fields * 8,
                dtype: Dtype::Int64,
                shape: vec![2, request_cap, fields],
                strides: vec![request_cap * fields, fields, 1],
            },
            BufferDescriptor {
                name: "tokens".into(),
                address: alloc_dev(64 * 4),
                nbytes: 64 * 4,
                dtype: Dtype::Int32,
                shape: vec![64],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "image_patches".into(),
                address: alloc_dev(vision_bytes),
                nbytes: vision_bytes,
                dtype: Dtype::Uint8,
                shape: vec![vision_bytes],
                strides: vec![1],
            },
        ];

        let frame_idx_off = alloc_host(4, 4);
        let sub_seq_off = alloc_host(8, 8);
        let tokens_off = alloc_host(64 * 4, 4);
        let image_off = alloc_host(vision_bytes, 8);

        let reserved_and_tokens = vec![
            InputBinding {
                buffer_name: "frame_index".into(),
                host_offset: frame_idx_off,
                nbytes: 4,
            },
            InputBinding {
                buffer_name: "submission_sequence".into(),
                host_offset: sub_seq_off,
                nbytes: 8,
            },
            InputBinding {
                buffer_name: "tokens".into(),
                host_offset: tokens_off,
                nbytes: 64 * 4,
            },
        ];

        let mut vision_inputs = reserved_and_tokens.clone();
        vision_inputs.push(InputBinding {
            buffer_name: "image_patches".into(),
            host_offset: image_off,
            nbytes: vision_bytes,
        });

        let pending_binding = if role == StageRole::Upstream {
            let nbytes = MAX_ACTIVE * 8;
            buffers.push(BufferDescriptor {
                name: PIPELINE_PENDING_BUFFER.into(),
                address: alloc_dev(nbytes),
                nbytes,
                dtype: Dtype::Int64,
                shape: vec![MAX_ACTIVE],
                strides: vec![1],
            });
            let host_offset = alloc_host(nbytes, 8);
            Some(InputBinding {
                buffer_name: PIPELINE_PENDING_BUFFER.into(),
                host_offset,
                nbytes,
            })
        } else {
            None
        };

        let mut make_boundary = |graph_name: &str,
                                 batch: usize,
                                 cols: usize|
         -> (Option<InputBinding>, Vec<OutputReadback>) {
            let nbytes = batch * cols * 2;
            match role {
                StageRole::Upstream => {
                    let name = format!("{PIPELINE_OUT_PREFIX}{graph_name}");
                    buffers.push(BufferDescriptor {
                        name: name.clone(),
                        address: alloc_dev(nbytes),
                        nbytes,
                        dtype: Dtype::Bfloat16,
                        shape: vec![batch, cols],
                        strides: vec![cols, 1],
                    });
                    (
                        None,
                        vec![OutputReadback {
                            buffer_name: name,
                            rank_zero_only: true,
                        }],
                    )
                }
                StageRole::Downstream => {
                    let name = format!("{PIPELINE_IN_PREFIX}{graph_name}");
                    buffers.push(BufferDescriptor {
                        name: name.clone(),
                        address: alloc_dev(nbytes),
                        nbytes,
                        dtype: Dtype::Bfloat16,
                        shape: vec![batch, cols],
                        strides: vec![cols, 1],
                    });
                    let host_offset = alloc_host(nbytes, 2);
                    (
                        Some(InputBinding {
                            buffer_name: name,
                            host_offset,
                            nbytes,
                        }),
                        vec![],
                    )
                }
            }
        };

        let (prefill_in, prefill_out) = make_boundary("prefill_b1_t64", 1, prefill_cols);
        let (term_in, term_out) = make_boundary("terminal_prefill_b1_t64", 1, prefill_cols);
        let (decode_in, decode_out) = make_boundary("decode_b4", MAX_ACTIVE, decode_cols);

        let mut prefill_inputs = reserved_and_tokens.clone();
        if let Some(binding) = prefill_in {
            prefill_inputs.push(binding);
        }
        let mut term_inputs = reserved_and_tokens.clone();
        if let Some(binding) = term_in {
            term_inputs.push(binding);
        }
        let mut decode_inputs = reserved_and_tokens.clone();
        if let Some(binding) = decode_in {
            decode_inputs.push(binding);
        }
        if let Some(binding) = pending_binding {
            decode_inputs.push(binding);
        }

        let base_graph =
            |name: &str,
             kind: GraphKind,
             handle: usize,
             batch_capacity: usize,
             token_capacity: usize,
             input_bindings: Vec<InputBinding>,
             output_bindings: Vec<OutputReadback>| GraphDescriptor {
                confidence_width: 0,
                draft_tokens: 0,
                name: name.into(),
                kind,
                sampling_mode: SamplingMode::General,
                handle,
                batch_capacity,
                token_capacity,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                estimated_duration_ns: 0,
                input_bindings,
                tuned_bindings: vec![],
                output_bindings,
            };

        let graphs = vec![
            base_graph(
                "init",
                GraphKind::Init,
                101,
                1,
                1,
                reserved_and_tokens.clone(),
                vec![],
            ),
            base_graph(
                "restore",
                GraphKind::Restore,
                102,
                1,
                1,
                reserved_and_tokens.clone(),
                vec![],
            ),
            base_graph(
                "snapshot",
                GraphKind::Snapshot,
                103,
                1,
                1,
                reserved_and_tokens.clone(),
                vec![],
            ),
            base_graph(
                "vision",
                GraphKind::Vision,
                104,
                1,
                16,
                vision_inputs,
                vec![],
            ),
            base_graph(
                "prefill_b1_t64",
                GraphKind::Prefill,
                105,
                1,
                64,
                prefill_inputs,
                prefill_out,
            ),
            base_graph(
                "terminal_prefill_b1_t64",
                GraphKind::TerminalPrefill,
                106,
                1,
                64,
                term_inputs,
                term_out,
            ),
            base_graph(
                "resume",
                GraphKind::Resume,
                107,
                1,
                1,
                reserved_and_tokens.clone(),
                vec![],
            ),
            base_graph(
                "decode_b4",
                GraphKind::Decode,
                108,
                MAX_ACTIVE,
                1,
                decode_inputs,
                decode_out,
            ),
        ];

        ExecutionManifest {
            engram: None,
            collectives: None,
            async_transfers: None,
            cache: cache.clone(),
            offload: None,
            abi_version: ABI_VERSION,
            completion_token_capacity: COMPLETION_TOKEN_CAP,
            context: 1,
            device: 0,
            max_active: MAX_ACTIVE,
            input_frame_bytes: (next_host_off + 7) & !7,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers,
            graphs,
            peer_copy_graphs: vec![],
            tuning_graphs: vec![],
            persistent_workers: vec![],
        }
    };
    (build(StageRole::Upstream), build(StageRole::Downstream))
}

fn active_record(generation: i64, fence: Fence, status: i64, token_id: i64) -> CompletionRecord {
    let emitted_count = if status == 1 && token_id >= 0 {
        1
    } else if status == 2 && token_id >= 0 {
        1
    } else {
        0
    };
    let mut tokens = vec![-1; COMPLETION_TOKEN_CAP];
    if emitted_count == 1 {
        tokens[0] = token_id;
    }
    CompletionRecord {
        generation,
        submission_sequence: fence.0 as i64,
        consumed_tokens: 1,
        generated_tokens: emitted_count,
        token_id: if emitted_count == 1 { token_id } else { -1 },
        status,
        error_code: if status == 3 { 77 } else { 0 },
        reserved: 0,
        vector: Some(TokenVector {
            emitted_count,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: 0,
            verification_width: 1,
            tokens,
        }),
    }
}

fn empty_records() -> Vec<CompletionRecord> {
    vec![CompletionRecord::default(); MAX_ACTIVE.next_power_of_two()]
}

#[derive(Clone, Debug)]
struct RecordedStep {
    graph_index: usize,
    uploads: Vec<(String, usize, Vec<u8>)>,
}

#[derive(Clone, Debug)]
struct MockOutcome {
    records: Vec<CompletionRecord>,
    outputs: Vec<BufferReadback>,
}

struct MockBackend {
    label: &'static str,
    manifest: ExecutionManifest,
    next_fence: u64,
    pending: VecDeque<FrameCompletion>,
    outcomes: Arc<Mutex<VecDeque<MockOutcome>>>,
    recorded_steps: Arc<Mutex<Vec<RecordedStep>>>,
    migration_log: Arc<Mutex<Vec<(&'static str, Vec<(PageId, PageId)>)>>>,
    fail_migration: Arc<AtomicBool>,
    migration_peer: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    closed: bool,
    drained: bool,
    borrowed_slab: Option<(Arc<numa::MappedSlab>, usize, bool)>,
    borrowed_meta: Option<(String, Dtype, Vec<usize>, usize)>,
}

impl MockBackend {
    fn new(
        label: &'static str,
        manifest: ExecutionManifest,
        outcomes: Arc<Mutex<VecDeque<MockOutcome>>>,
        recorded_steps: Arc<Mutex<Vec<RecordedStep>>>,
        migration_log: Arc<Mutex<Vec<(&'static str, Vec<(PageId, PageId)>)>>>,
    ) -> Self {
        Self {
            label,
            manifest,
            next_fence: 1,
            pending: VecDeque::new(),
            outcomes,
            recorded_steps,
            migration_log,
            fail_migration: Arc::new(AtomicBool::new(false)),
            migration_peer: None,
            closed: false,
            drained: true,
            borrowed_slab: None,
            borrowed_meta: None,
        }
    }

    fn with_borrowed_slab(mut self, slab_bytes: usize, offset: usize, expose_slab: bool) -> Self {
        let mut buf = BoundaryBuffer::new(None);
        buf.ensure_capacity(slab_bytes).unwrap();
        let slab = Arc::clone(buf.slab().unwrap());
        unsafe {
            std::ptr::write_bytes(slab.as_ptr() as *mut u8, 0x5a, slab.capacity());
        }
        self.borrowed_slab = Some((slab, offset, expose_slab));
        self
    }
}

impl StageBackend for MockBackend {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn can_submit_step(
        &self,
        _graph: usize,
        requires_empty_queue: bool,
        _blocks_following: bool,
    ) -> bool {
        !self.closed
            && (self.pending.is_empty() || (!requires_empty_queue && self.pending.len() < 2))
    }

    fn next_fence(&self) -> Result<Fence> {
        if self.closed {
            return Err(Error::execution(ExecutionError::Closed, "mock closed"));
        }
        Ok(Fence(self.next_fence))
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        boundary: Option<&Arc<BoundaryBuffer>>,
    ) -> Result<Option<Fence>> {
        if let Some(source) = boundary {
            let payload = uploads.last().unwrap().bytes;
            assert!(std::ptr::eq(payload, &source[..payload.len()]));
        }
        if self.closed {
            return Err(Error::execution(ExecutionError::Closed, "mock closed"));
        }
        if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
            return Ok(None);
        }
        let fence = Fence(self.next_fence);
        self.next_fence += 1;
        let captured = RecordedStep {
            graph_index: graph,
            uploads: uploads
                .iter()
                .map(|upload| {
                    (
                        upload.buffer.to_owned(),
                        upload.offset,
                        upload.bytes.to_vec(),
                    )
                })
                .collect(),
        };
        self.recorded_steps.lock().unwrap().push(captured);

        let outcome = self
            .outcomes
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| MockOutcome {
                records: empty_records(),
                outputs: vec![],
            });
        self.pending.push_back(FrameCompletion {
            fence,
            graph_index: graph,
            timing: ExecutionTiming::default(),
            records: outcome.records.into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: outcome.outputs,
        });
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if self.closed {
            return Err(Error::execution(ExecutionError::Closed, "mock closed"));
        }
        Ok(self.pending.pop_front())
    }

    fn poll_borrowed_outputs(&mut self) -> Result<Option<FrameCompletion>> {
        let Some((ref slab, offset, _)) = self.borrowed_slab else {
            return self.poll();
        };
        if self.closed {
            return Err(Error::execution(ExecutionError::Closed, "mock closed"));
        }
        let Some(mut comp) = self.pending.pop_front() else {
            return Ok(None);
        };
        if let Some(out) = comp.outputs.pop() {
            let end = offset + out.bytes.len();
            assert!(end <= slab.capacity(), "borrowed slab test capacity exceeded");
            unsafe {
                std::ptr::copy_nonoverlapping(
                    out.bytes.as_ptr(),
                    (slab.as_ptr() as *mut u8).add(offset),
                    out.bytes.len(),
                );
            }
            self.borrowed_meta = Some((out.buffer_name, out.dtype, out.shape, out.bytes.len()));
        } else {
            self.borrowed_meta = None;
        }
        assert!(comp.outputs.is_empty());
        Ok(Some(comp))
    }

    fn output_readback_slab(&self) -> Option<Arc<numa::MappedSlab>> {
        self.borrowed_slab
            .as_ref()
            .and_then(|(slab, _, expose)| expose.then(|| Arc::clone(slab)))
    }

    fn borrowed_output_readbacks(
        &self,
        _graph_index: usize,
    ) -> Result<Option<Vec<crate::execution::transport::BorrowedOutputReadback<'_>>>> {
        let Some((ref slab, offset, expose)) = self.borrowed_slab else {
            return Ok(None);
        };
        if !self.pending.is_empty() {
            return Err(stage_err("cannot borrow while frames are pending"));
        }
        let Some((ref name, dtype, ref shape, len)) = self.borrowed_meta else {
            return Ok(Some(Vec::new()));
        };
        let bytes = unsafe { std::slice::from_raw_parts(slab.as_ptr().add(offset), len) };
        Ok(Some(vec![
            crate::execution::transport::BorrowedOutputReadback {
                buffer_name: name,
                dtype,
                shape,
                bytes,
                host_offset: offset,
                slab_ptr: expose.then(|| slab.as_ptr() as usize),
            },
        ]))
    }

    fn park(&self) -> bool {
        false
    }

    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn is_poisoned(&self) -> bool {
        false
    }

    fn synchronize_idle(&self) -> Result<()> {
        Ok(())
    }

    fn migrate_kv_pages(&mut self, pairs: &[(PageId, PageId)]) -> Result<()> {
        if let Some((ready, other)) = self.migration_peer.take() {
            ready.send(()).unwrap();
            other.recv_timeout(Duration::from_secs(5)).expect("peer did not start copying");
        }
        if self.fail_migration.load(Ordering::Relaxed) {
            return Err(Error::execution(
                ExecutionError::State,
                format!("{} simulated KV migration failure", self.label),
            ));
        }
        self.migration_log
            .lock()
            .unwrap()
            .push((self.label, pairs.to_vec()));
        Ok(())
    }

    fn close(&mut self) -> Shutdown {
        self.closed = true;
        Shutdown {
            drained: self.drained,
            error: None,
        }
    }
}

fn temp_key_path(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "flare-stage-key-test-{}-{}-{tag}",
        std::process::id(),
        id
    ))
}

#[test]
fn secret_file_loading_enforces_hex_length_permissions_and_redaction() {
    let secret_no_nl = StageSecret::parse_hex(TEST_SECRET_HEX.as_bytes()).unwrap();
    let secret_lf = StageSecret::parse_hex(format!("{TEST_SECRET_HEX}\n").as_bytes()).unwrap();
    let secret_crlf =
        StageSecret::parse_hex(format!("{}\r\n", TEST_SECRET_HEX.to_uppercase()).as_bytes())
            .unwrap();
    assert_eq!(
        secret_no_nl.mac(b"d", &[b"x"]),
        secret_lf.mac(b"d", &[b"x"])
    );
    assert_eq!(
        secret_no_nl.mac(b"d", &[b"x"]),
        secret_crlf.mac(b"d", &[b"x"])
    );
    assert_eq!(format!("{secret_no_nl:?}"), "StageSecret(<redacted>)");
    assert!(!format!("{secret_no_nl:?}").contains("0123"));

    for bad in [
        &TEST_SECRET_HEX[..63],
        &format!("{TEST_SECRET_HEX}a"),
        &format!("{}z", &TEST_SECRET_HEX[..63]),
        &format!("{TEST_SECRET_HEX}\n\n"),
    ] {
        let err = StageSecret::parse_hex(bad.as_bytes()).unwrap_err();
        assert!(!err.to_string().contains("01234567"));
    }

    let path = temp_key_path("perm");
    std::fs::write(&path, format!("{TEST_SECRET_HEX}\n")).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        let err = StageSecret::load_file(&path).unwrap_err();
        assert!(err.to_string().contains("0600"), "unexpected error: {err}");
        assert!(!err.to_string().contains(TEST_SECRET_HEX));

        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let loaded = StageSecret::load_file(&path).unwrap();
    assert_eq!(loaded.mac(b"d", &[b"x"]), secret_no_nl.mac(b"d", &[b"x"]));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn address_policy_allows_loopback_and_private_and_rejects_public_and_wildcard() {
    // Exercise both spellings at the upper end of each RFC 1918 prefix.
    for private in [
        std::net::Ipv4Addr::new(10, 255, 255, 254),
        std::net::Ipv4Addr::new(172, 31, 255, 254),
        std::net::Ipv4Addr::new(192, 168, 255, 254),
    ] {
        for ok in [format!("{private}:9100"), format!("[{}]:9100", private.to_ipv6_mapped())] {
            let parsed = parse_stage_addr(&ok, false).unwrap_or_else(|e| panic!("{ok}: {e}"));
            assert!(is_allowed_stage_ip(parsed.ip()));
        }
    }
    for ok in [
        "127.0.0.1:9100",
        "localhost:9100",
        "[::1]:9100",
        "169.254.1.2:9100",
        "[fd12:3456::1]:9100",
        "[fe80::1]:9100",
    ] {
        let parsed = parse_stage_addr(ok, false).unwrap_or_else(|e| panic!("{ok}: {e}"));
        assert!(is_allowed_stage_ip(parsed.ip()));
    }

    assert!(parse_stage_addr("127.0.0.1:0", true).is_ok());

    for bad in [
        "",
        "127.0.0.1:0",
        "0.0.0.0:9100",
        "[::]:9100",
        "8.8.8.8:9100",
        "1.1.1.1:9100",
        "[2001:4860:4860::8888]:9100",
        "[::ffff:8.8.8.8]:9100",
        "224.0.0.1:9100",
        "255.255.255.255:9100",
        "example.com:9100",
    ] {
        assert!(
            parse_stage_addr(bad, false).is_err(),
            "address {bad:?} must be rejected"
        );
    }

    assert!(!is_allowed_stage_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED)));
    assert!(!is_allowed_stage_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED)));
}

#[test]
fn prefill_rows_graph_keeps_its_own_matrix() {
    let (mut up, mut down) = pipeline_manifests(256, 64, 1024, Some(test_cache_geometry(128, 16)));
    // A graph called prefill_rows had this output name before shared
    // storage existed. Its rank-two allocation is already the wire view.
    let graph = &mut up.graphs[G_PREFILL];
    graph.name = "prefill_rows".into();
    let old = std::mem::replace(
        &mut graph.output_bindings[0].buffer_name,
        protocol::PREFILL_ROWS.into(),
    );
    up.buffers.iter_mut().find(|b| b.name == old).unwrap().name = protocol::PREFILL_ROWS.into();
    let graph = &mut down.graphs[G_PREFILL];
    let old = format!("{PIPELINE_IN_PREFIX}{}", graph.name);
    let new = format!("{PIPELINE_IN_PREFIX}prefill_rows");
    graph.name = "prefill_rows".into();
    graph.input_bindings.iter_mut().find(|b| b.buffer_name == old).unwrap().buffer_name = new.clone();
    down.buffers.iter_mut().find(|b| b.name == old).unwrap().name = new;
    up.validate().unwrap();
    down.validate().unwrap();
    assert_eq!(up.max_output_readback_bytes(true).unwrap(), 512);
    let graph = &up.graphs[G_PREFILL];
    let resolved = protocol::resolve_output(&up, graph, &graph.output_bindings[0]).unwrap();
    assert!(matches!(resolved, std::borrow::Cow::Borrowed(_)));
    assert_eq!(resolved.shape, [1, 256]);
    let a = StageSummary::from_manifest(&up, StageRole::Upstream, &test_metadata("aaaa", Some(8))).unwrap();
    let b = StageSummary::from_manifest(&down, StageRole::Downstream, &test_metadata("bbbb", Some(8))).unwrap();
    StageSummary::verify_pair(&a, &b).unwrap();
}

#[test]
fn shared_prefill_output_copies_only_the_graph_matrix() {
    let (mut up, down) = pipeline_manifests(256, 64, 1024, Some(test_cache_geometry(128, 16)));
    let meta = test_metadata("aaaa", Some(8));
    let original = StageSummary::from_manifest(&up, StageRole::Upstream, &meta).unwrap();
    let downstream = StageSummary::from_manifest(
        &down, StageRole::Downstream, &test_metadata("bbbb", Some(8)),
    ).unwrap();
    let rows = protocol::PREFILL_ROWS;
    let old = [G_PREFILL, G_TERMINAL_PREFILL].map(|i| {
        std::mem::replace(&mut up.graphs[i].output_bindings[0].buffer_name, rows.into())
    });
    up.buffers.retain(|b| !old.contains(&b.name));
    up.buffers.push(BufferDescriptor {
        name: rows.into(),
        address: 0x2000_0000,
        nbytes: 1024,
        dtype: Dtype::Bfloat16,
        shape: vec![1, 128, 4],
        strides: vec![512, 4, 1],
    });
    let summary = StageSummary::from_manifest(&up, StageRole::Upstream, &meta).unwrap();
    assert_eq!(summary, original);
    StageSummary::verify_pair(&summary, &downstream).unwrap();
    assert_eq!(up.max_output_readback_bytes(true).unwrap(), 512);
    assert_eq!(up.max_output_readback_bytes(false).unwrap(), 0);
    for (i, tokens) in [(G_PREFILL, 128), (G_TERMINAL_PREFILL, 8), (G_PREFILL, 64)] {
        let mut graph = up.graphs[i].clone();
        graph.token_capacity = tokens;
        let out = protocol::resolve_output(&up, &graph, &graph.output_bindings[0]).unwrap();
        assert_eq!(out.address, 0x2000_0000);
        assert_eq!(out.nbytes, tokens * 8);
        assert_eq!(out.shape, [1, tokens * 4]);
        assert_eq!(out.strides, [tokens * 4, 1]);
    }
    let mut bad = up.clone();
    bad.graphs[G_DECODE].output_bindings[0].buffer_name = rows.into();
    assert!(bad.validate().is_err());
    for n in [0, 129, usize::MAX] {
        let mut graph = up.graphs[G_PREFILL].clone();
        graph.token_capacity = n;
        assert!(protocol::resolve_output(&up, &graph, &graph.output_bindings[0]).is_err());
    }
    let mut bad = up.clone();
    bad.graphs[G_PREFILL].output_bindings[0].rank_zero_only = false;
    assert!(bad.validate().is_err());
    for (strides, bytes) in [([512, 5, 1], 1024), ([512, 4, 1], 1023)] {
        let mut bad = up.clone();
        let buf = bad.buffers.last_mut().unwrap();
        buf.strides = strides.into();
        buf.nbytes = bytes;
        let graph = &bad.graphs[G_PREFILL];
        assert!(protocol::resolve_output(&bad, graph, &graph.output_bindings[0]).is_err());
    }
    for shape in [vec![1, 32, 16], vec![1, 512], vec![1, usize::MAX, 4]] {
        let mut bad = up.clone();
        bad.buffers.last_mut().unwrap().shape = shape;
        let graph = &bad.graphs[G_PREFILL];
        assert!(protocol::resolve_output(&bad, graph, &graph.output_bindings[0]).is_err());
    }
}

#[test]
fn manifest_validation_enforces_stage_contracts_and_rejects_unsupported_kinds() {
    let cache = Some(test_cache_geometry(128, 16));
    let (up, down) = pipeline_manifests(256, 64, 1024, cache);
    assert!(has_pipeline_bindings(&up));
    assert!(has_pipeline_bindings(&down));
    assert!(!has_pipeline_bindings(&crate::execution::tests::manifest()));

    let up_meta = test_metadata("aaaa", Some(8));
    let down_meta = test_metadata("bbbb", Some(8));
    let up_sum = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let down_sum = StageSummary::from_manifest(&down, StageRole::Downstream, &down_meta).unwrap();
    StageSummary::verify_pair(&up_sum, &down_sum).unwrap();

    let mut paired = up_sum.clone();
    paired.offload = true;
    assert!(StageSummary::verify_pair(&paired, &down_sum).is_err());
    let mut other = down_sum.clone();
    other.offload = true;
    StageSummary::verify_pair(&paired, &other).unwrap();
    assert_eq!(
        StageSummary::decode(&paired.encode().unwrap()).unwrap(),
        paired
    );

    // Inverted roles must fail closed.
    assert!(StageSummary::from_manifest(&up, StageRole::Downstream, &up_meta).is_err());
    assert!(StageSummary::from_manifest(&down, StageRole::Upstream, &down_meta).is_err());

    // Normal non-pipeline core must fail closed as either stage.
    let ordinary = crate::execution::tests::manifest();
    assert!(
        StageSummary::from_manifest(&ordinary, StageRole::Upstream, &StageMetadata::default())
            .is_err()
    );
    assert!(
        StageSummary::from_manifest(&ordinary, StageRole::Downstream, &StageMetadata::default())
            .is_err()
    );

    // Speculative, Mixed, ScoredPrefill, and Diffusion graphs are rejected.
    for bad_kind in [
        GraphKind::Speculative,
        GraphKind::Mixed,
        GraphKind::ScoredPrefill,
        GraphKind::DiffusionEncode,
        GraphKind::DiffusionDenoise,
        GraphKind::DiffusionDecode,
    ] {
        assert!(!is_supported_pipeline_graph_kind(bad_kind));
    }
    let mut spec_up = up.clone();
    spec_up.graphs[G_DECODE].kind = GraphKind::Speculative;
    spec_up.graphs[G_DECODE].token_capacity = 2;
    spec_up.graphs[G_DECODE].draft_tokens = 1;
    spec_up.graphs[G_DECODE].packed_token_capacity = MAX_ACTIVE * 2;
    assert!(StageSummary::from_manifest(&spec_up, StageRole::Upstream, &up_meta).is_err());

    // rank_zero_only = false on upstream boundary is rejected.
    let mut peer_out = up.clone();
    peer_out.graphs[G_DECODE].output_bindings[0].rank_zero_only = false;
    assert!(StageSummary::from_manifest(&peer_out, StageRole::Upstream, &up_meta).is_err());

    // Wrong boundary dtype (Float16 instead of Bfloat16) is rejected.
    let mut bad_dtype = up.clone();
    let out_name = format!("{PIPELINE_OUT_PREFIX}decode_b4");
    bad_dtype
        .buffers
        .iter_mut()
        .find(|b| b.name == out_name)
        .unwrap()
        .dtype = Dtype::Float16;
    assert!(StageSummary::from_manifest(&bad_dtype, StageRole::Upstream, &up_meta).is_err());

    // Missing pipeline_pending on Decode is rejected.
    let mut no_pending = up.clone();
    no_pending.graphs[G_DECODE]
        .input_bindings
        .retain(|b| b.buffer_name != PIPELINE_PENDING_BUFFER);
    assert!(StageSummary::from_manifest(&no_pending, StageRole::Upstream, &up_meta).is_err());

    // Stray pipeline_pending on Prefill is rejected.
    let mut bad_pending_graph = up.clone();
    let pending_binding = bad_pending_graph.graphs[G_DECODE]
        .input_bindings
        .iter()
        .find(|b| b.buffer_name == PIPELINE_PENDING_BUFFER)
        .unwrap()
        .clone();
    bad_pending_graph.graphs[G_PREFILL]
        .input_bindings
        .push(pending_binding);
    assert!(
        StageSummary::from_manifest(&bad_pending_graph, StageRole::Upstream, &up_meta).is_err()
    );

    // Invalid device_pages bounds are rejected.
    assert!(
        StageSummary::from_manifest(&up, StageRole::Upstream, &test_metadata("aaaa", Some(0)))
            .is_err()
    );
    assert!(
        StageSummary::from_manifest(&up, StageRole::Upstream, &test_metadata("aaaa", Some(17)))
            .is_err()
    );
}

#[test]
fn handshake_rejects_secret_mismatch_replay_and_schema_or_tier_mismatches() {
    let cache = Some(test_cache_geometry(128, 16));
    let (up, down) = pipeline_manifests(128, 64, 1024, cache);
    let up_meta = test_metadata("up-core", Some(8));
    let down_meta = test_metadata("down-core", Some(8));

    // 1. Summary-level mismatch matrix (page_tokens, page_capacity, device_pages tier start,
    //    boundary width, max_sequence_tokens, graph order).
    let up_sum = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let down_sum = StageSummary::from_manifest(&down, StageRole::Downstream, &down_meta).unwrap();

    let mut bad_tier = down_sum.clone();
    bad_tier.cache.as_mut().unwrap().effective_device_pages = Some(12);
    assert!(
        StageSummary::verify_pair(&up_sum, &bad_tier)
            .unwrap_err()
            .to_string()
            .contains("device_pages")
    );

    let mut bad_page_tokens = down_sum.clone();
    bad_page_tokens.cache.as_mut().unwrap().page_tokens = 64;
    assert!(StageSummary::verify_pair(&up_sum, &bad_page_tokens).is_err());

    let mut bad_page_cap = down_sum.clone();
    bad_page_cap.cache.as_mut().unwrap().page_capacity = 32;
    assert!(StageSummary::verify_pair(&up_sum, &bad_page_cap).is_err());

    let mut bad_seq_limit = down_sum.clone();
    bad_seq_limit.max_sequence_tokens = Some(8192);
    assert!(StageSummary::verify_pair(&up_sum, &bad_seq_limit).is_err());

    let mut bad_boundary = down_sum.clone();
    let boundary = bad_boundary.graphs[G_DECODE].boundary.as_mut().unwrap();
    boundary.shape[1] += 16;
    boundary.nbytes += MAX_ACTIVE * 16 * 2;
    assert!(StageSummary::verify_pair(&up_sum, &bad_boundary).is_err());

    let mut bad_order = down_sum.clone();
    bad_order.graphs.swap(G_INIT, G_RESTORE);
    assert!(StageSummary::verify_pair(&up_sum, &bad_order).is_err());

    // 2. Wrong secret over live loopback TCP fails on both upstream and downstream.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let up_clone = up.clone();
    let up_meta_clone = up_meta.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let server_handle = thread::spawn(move || {
        let backend = MockBackend::new(
            "A",
            up_clone.clone(),
            Arc::new(Mutex::new(VecDeque::new())),
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        let summary =
            StageSummary::from_manifest(&up_clone, StageRole::Upstream, &up_meta_clone).unwrap();
        serve_upstream_on_listener(backend, listener, &test_secret(), &summary, &stop_srv)
    });
    let down_backend = MockBackend::new(
        "B",
        down.clone(),
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let err = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr,
            extra_connect_addrs: Vec::new(),
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: other_secret(),
            metadata: down_meta.clone(),
        },
    )
    .err()
    .expect("wrong secret must fail handshake");
    assert!(
        err.to_string().contains("authentication failed"),
        "unexpected error: {err}"
    );
    assert!(!err.to_string().contains(TEST_SECRET_HEX));
    assert!(!err.to_string().contains(OTHER_SECRET_HEX));
    let shutdown = server_handle.join().unwrap();
    assert!(shutdown.drained);
    assert!(shutdown.error.is_some());

    // 3. Replaying a valid captured HELLO_CLIENT without possessing the secret fails confirmation
    //    because upstream mixes a fresh server_nonce into HELLO_CONFIRM.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let up_sum_srv = up_sum.clone();
    let srv_thread = thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut ch = StageChannel::new(stream).unwrap();
        ch.handshake_upstream_with_nonce(&test_secret(), &up_sum_srv, [0x77u8; 32])
    });
    let mut raw = TcpStream::connect(addr).unwrap();
    let down_bytes = down_sum.encode().unwrap();
    let client_nonce = [0x11u8; 32];
    let version = super::protocol::PROTOCOL_VERSION.to_le_bytes();
    let client_mac = test_secret().mac(
        b"flare-stage-client-hello-v1",
        &[&version, &client_nonce, &down_bytes],
    );
    let mut hello = Vec::new();
    hello.extend_from_slice(b"FLRPIPE1");
    hello.extend_from_slice(&version);
    hello.extend_from_slice(&client_nonce);
    hello.extend_from_slice(&(down_bytes.len() as u32).to_le_bytes());
    hello.extend_from_slice(&down_bytes);
    hello.extend_from_slice(&client_mac);
    let mut envelope = vec![TAG_HELLO_CLIENT];
    envelope.extend_from_slice(&(hello.len() as u32).to_le_bytes());
    envelope.extend_from_slice(&hello);
    raw.write_all(&envelope).unwrap();
    // Read upstream HELLO_SERVER challenge before replying with a stale confirmation MAC.
    let mut reply_prefix = [0u8; 5];
    raw.read_exact(&mut reply_prefix).unwrap();
    assert_eq!(reply_prefix[0], super::protocol::TAG_HELLO_SERVER);
    let reply_len = u32::from_le_bytes(reply_prefix[1..5].try_into().unwrap()) as usize;
    let mut reply_body = vec![0u8; reply_len];
    raw.read_exact(&mut reply_body).unwrap();
    // Send a forged/replayed confirmation MAC computed for a stale server nonce.
    let stale_confirm = [0x99u8; 32];
    let mut confirm_frame = vec![super::protocol::TAG_HELLO_CONFIRM];
    confirm_frame.extend_from_slice(&32u32.to_le_bytes());
    confirm_frame.extend_from_slice(&stale_confirm);
    raw.write_all(&confirm_frame).unwrap();
    let replay_err = srv_thread
        .join()
        .unwrap()
        .expect_err("replayed handshake confirmation must fail");
    assert!(
        replay_err.to_string().contains("confirmation failed"),
        "unexpected error: {replay_err}"
    );
}

#[test]
fn serial_generation_vision_snapshot_restore_resume_cancel_and_large_payloads() {
    run_generation(false)
}

#[test]
fn overlap_only_prefill_and_wait_for_terminal_sample_before_decode() {
    run_generation(true)
}

fn run_generation(overlap: bool) {
    // Use >256 KiB vision input and >256 KiB prefill boundary to exercise vectored large-payload framing.
    let vision_bytes = 320 * 1024;
    let prefill_cols = 200 * 1024; // 1 * 200 Ki * 2 = 400 KiB BF16 boundary
    let decode_cols = 64; // 4 * 64 * 2 = 512 B BF16 boundary
    let cache = Some(test_cache_geometry(128, 16));
    let (up, down) = pipeline_manifests(prefill_cols, decode_cols, vision_bytes, cache);

    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let down_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let up_steps = Arc::new(Mutex::new(Vec::new()));
    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let mig_log = Arc::new(Mutex::new(Vec::new()));

    let prefill_boundary_bytes: Vec<u8> = (0..(prefill_cols * 2))
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    let term_boundary_bytes: Vec<u8> = (0..(prefill_cols * 2))
        .map(|i| ((i * 17 + 3) & 0xff) as u8)
        .collect();
    let decode1_boundary_bytes: Vec<u8> = (0..(MAX_ACTIVE * decode_cols * 2))
        .map(|i| ((i * 13 + 5) & 0xff) as u8)
        .collect();
    let decode2_boundary_bytes: Vec<u8> = (0..(MAX_ACTIVE * decode_cols * 2))
        .map(|i| ((i * 29 + 11) & 0xff) as u8)
        .collect();
    let decode3_boundary_bytes: Vec<u8> = (0..(MAX_ACTIVE * decode_cols * 2))
        .map(|i| ((i * 43 + 19) & 0xff) as u8)
        .collect();

    let mk_boundary =
        |graph_name: &str, batch: usize, cols: usize, bytes: Vec<u8>| BufferReadback {
            buffer_name: format!("{PIPELINE_OUT_PREFIX}{graph_name}"),
            dtype: Dtype::Bfloat16,
            shape: vec![batch, cols],
            bytes,
        };

    // Script 12 coordinated steps on A and B.
    // Step 1: Init slot 0 (gen 1)
    let mut rec = empty_records();
    rec[0] = active_record(1, Fence(1), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 2: Vision slot 0 (gen 1) with 320 KiB image payload
    let mut rec = empty_records();
    rec[0] = active_record(1, Fence(2), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 3: Prefill non-final chunk (slot 0, gen 1, token_id = -1) with 400 KiB boundary
    let mut rec = empty_records();
    rec[0] = active_record(1, Fence(3), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![mk_boundary(
            "prefill_b1_t64",
            1,
            prefill_cols,
            prefill_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 4: TerminalPrefill (slot 0, gen 1) emits token 101 on B (dummy token on A ignored)
    let mut rec_up = empty_records();
    rec_up[0] = active_record(1, Fence(4), 1, 9999);
    let mut rec_down = empty_records();
    rec_down[0] = active_record(1, Fence(4), 1, 101);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![mk_boundary(
            "terminal_prefill_b1_t64",
            1,
            prefill_cols,
            term_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    // Step 5: Snapshot (BoundaryKind::Prompt) on slot 0 (gen 1) — must preserve pending_tokens[0] == 101!
    let mut rec = empty_records();
    rec[0] = active_record(1, Fence(5), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 6: Decode 1 on slot 0 (gen 1) — A must see pending_tokens == [101, -1, -1, -1], B emits 202.
    let mut rec_up = empty_records();
    rec_up[0] = active_record(1, Fence(6), 1, -1);
    let mut rec_down = empty_records();
    rec_down[0] = active_record(1, Fence(6), 1, 202);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![mk_boundary(
            "decode_b4",
            MAX_ACTIVE,
            decode_cols,
            decode1_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    // Step 7: Interleaved Init on slot 1 (gen 2) while slot 0 is inactive (status == 0).
    let mut rec = empty_records();
    rec[1] = active_record(2, Fence(7), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 8: Interleaved TerminalPrefill on slot 1 (gen 2) emits 303; slot 0 stays 202.
    let mut rec_up = empty_records();
    rec_up[1] = active_record(2, Fence(8), 1, -1);
    let mut rec_down = empty_records();
    rec_down[1] = active_record(2, Fence(8), 1, 303);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![mk_boundary(
            "terminal_prefill_b1_t64",
            1,
            prefill_cols,
            term_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    // Step 9: Decode 2 on slots 0 and 1 — A sees [202, 303, -1, -1]; slot 0 finishes (status=2), slot 1 emits 404.
    let mut rec_up = empty_records();
    rec_up[0] = active_record(1, Fence(9), 1, -1);
    rec_up[1] = active_record(2, Fence(9), 1, -1);
    let mut rec_down = empty_records();
    rec_down[0] = active_record(1, Fence(9), 2, 2);
    rec_down[1] = active_record(2, Fence(9), 1, 404);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![mk_boundary(
            "decode_b4",
            MAX_ACTIVE,
            decode_cols,
            decode2_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    // Step 10: Simulate cancellation of slot 1 and reuse by gen 3 via Restore (clears 404 -> -1).
    let mut rec = empty_records();
    rec[1] = active_record(3, Fence(10), 1, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec.clone(),
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec,
        outputs: vec![],
    });

    // Step 11: Resume on slot 1 (gen 3) — A has dummy token 7777 (ignored), B emits 505.
    let mut rec_up = empty_records();
    rec_up[1] = active_record(3, Fence(11), 1, 7777);
    let mut rec_down = empty_records();
    rec_down[1] = active_record(3, Fence(11), 1, 505);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    // Step 12: Decode 3 on slot 1 (gen 3) — A must see [-1, 505, -1, -1].
    let mut rec_up = empty_records();
    rec_up[1] = active_record(3, Fence(12), 1, -1);
    let mut rec_down = empty_records();
    rec_down[1] = active_record(3, Fence(12), 1, 606);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_up,
        outputs: vec![mk_boundary(
            "decode_b4",
            MAX_ACTIVE,
            decode_cols,
            decode3_boundary_bytes.clone(),
        )],
    });
    down_outcomes.lock().unwrap().push_back(MockOutcome {
        records: rec_down,
        outputs: vec![],
    });

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let up_meta = test_metadata("up-core", Some(8));
    let down_meta = test_metadata("down-core", Some(8));

    let up_steps_srv = Arc::clone(&up_steps);
    let mig_log_srv = Arc::clone(&mig_log);
    let server_handle = thread::spawn(move || {
        let summary = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
        let backend = MockBackend::new("A", up, up_outcomes, up_steps_srv, mig_log_srv);
        serve_upstream_on_listener(backend, listener, &test_secret(), &summary, &stop_srv)
    });

    let down_backend = MockBackend::new(
        "B",
        down,
        down_outcomes,
        Arc::clone(&down_steps),
        Arc::clone(&mig_log),
    );
    let mut client = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr,
            extra_connect_addrs: Vec::new(),
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
    )
    .unwrap();

    let tok_bytes: Vec<u8> = [10i32, 20, 30, 40]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let vision_payload: Vec<u8> = (0..vision_bytes)
        .map(|i| ((i * 7 + 3) & 0xff) as u8)
        .collect();
    let tok_upload = [Upload {
        buffer: "tokens",
        offset: 0,
        bytes: &tok_bytes,
    }];

    // A feedback barrier must stop further submissions before they reach A.
    let run_step = |client: &mut StageClient<MockBackend>, graph: usize, uploads: &[Upload<'_>]| {
        assert!(client.can_submit_with_slots(graph, false, true, 0));
        let expected_fence = client.next_fence().unwrap();
        let fence = client
            .submit_step(graph, uploads, false, true)
            .unwrap()
            .expect("idle client must accept step");
        assert_eq!(fence, expected_fence);
        // A new prefill has to wait for this frame, even with a free local slot.
        assert!(!client.can_submit_with_slots(G_PREFILL, false, false, 0));
        assert!(!client.can_submit_with_slots(graph, false, false, 0));
        assert_eq!(
            client.submit_step(graph, uploads, false, false).unwrap(),
            None
        );
        let completion = client.poll().unwrap().expect("mock step completes on poll");
        assert_eq!(completion.fence, fence);
        assert_eq!(completion.graph_index, graph);
        completion
    };

    run_step(&mut client, G_INIT, &tok_upload);
    assert_eq!(client.pending_tokens(), &[-1, -1, -1, -1]);

    run_step(
        &mut client,
        G_VISION,
        &[
            Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &tok_bytes,
            },
            Upload {
                buffer: "image_patches",
                offset: 0,
                bytes: &vision_payload,
            },
        ],
    );
    assert_eq!(client.pending_tokens(), &[-1, -1, -1, -1]);

    if overlap {
        let pre = client
            .submit_step(G_PREFILL, &tok_upload, false, false)
            .unwrap()
            .unwrap();
        let timing = client.last_stage_timing().unwrap();
        let handoff = timing.handoff_ns;
        assert!(handoff >= timing.upstream_ns && timing.upstream_ns > 0);
        assert!(handoff >= timing.boundary_read_ns);
        assert!(timing.boundary_bytes > 0);
        assert!(timing.local_submit_ns > 0);
        assert!(client.can_submit_with_slots(G_PREFILL, false, false, 0));
        assert!(!client.can_submit_with_slots(G_PREFILL, true, false, 0));
        for graph in [G_DECODE, G_INIT, G_SNAPSHOT, G_RESTORE, G_RESUME, G_VISION] {
            assert_eq!(
                client
                    .submit_step(graph, &tok_upload, false, false)
                    .unwrap(),
                None
            );
        }
        assert!(client.migrate_kv_pages(&[(PageId(0), PageId(1))]).is_err());
        let tail = client
            .submit_step(G_TERMINAL_PREFILL, &tok_upload, false, true)
            .unwrap()
            .unwrap();
        assert_eq!(client.outstanding(), 2);
        assert!(!client.can_submit_with_slots(G_PREFILL, false, false, 0));
        let completion = client.poll().unwrap().unwrap();
        assert_eq!(completion.fence, pre);
        assert_eq!(completion.timing.wall_ns, handoff);
        assert_eq!(completion.timing.gpu_ns, [None; 16]);
        assert_eq!(client.pending_tokens(), &[-1, -1, -1, -1]);
        assert!(!client.can_submit_with_slots(G_PREFILL, false, false, 0));
        assert!(!client.can_submit_with_slots(G_DECODE, false, false, 0));
        assert_eq!(client.poll().unwrap().unwrap().fence, tail);
        assert!(client.last_stage_timing().is_none());
    } else {
        run_step(&mut client, G_PREFILL, &tok_upload);
        assert_eq!(client.pending_tokens(), &[-1, -1, -1, -1]);
        run_step(&mut client, G_TERMINAL_PREFILL, &tok_upload);
    }
    assert_eq!(client.pending_tokens(), &[101, -1, -1, -1]);

    // Prompt snapshot must preserve pending_tokens[0] == 101.
    run_step(&mut client, G_SNAPSHOT, &tok_upload);
    assert_eq!(client.pending_tokens(), &[101, -1, -1, -1]);

    run_step(&mut client, G_DECODE, &tok_upload);
    assert_eq!(client.pending_tokens(), &[202, -1, -1, -1]);

    run_step(&mut client, G_INIT, &tok_upload);
    assert_eq!(client.pending_tokens(), &[202, -1, -1, -1]);

    run_step(&mut client, G_TERMINAL_PREFILL, &tok_upload);
    assert_eq!(client.pending_tokens(), &[202, 303, -1, -1]);

    run_step(&mut client, G_DECODE, &tok_upload);
    assert_eq!(client.pending_tokens(), &[-1, 404, -1, -1]);

    run_step(&mut client, G_RESTORE, &tok_upload);
    assert_eq!(client.pending_tokens(), &[-1, -1, -1, -1]);

    run_step(&mut client, G_RESUME, &tok_upload);
    assert_eq!(client.pending_tokens(), &[-1, 505, -1, -1]);

    run_step(&mut client, G_DECODE, &tok_upload);
    assert_eq!(client.pending_tokens(), &[-1, 606, -1, -1]);

    // Verify captured uploads on Stage A and Stage B.
    let a_steps = up_steps.lock().unwrap();
    let b_steps = down_steps.lock().unwrap();
    assert_eq!(a_steps.len(), 12);
    assert_eq!(b_steps.len(), 12);

    // Vision large upload mirrored byte-for-byte.
    assert_eq!(a_steps[1].uploads[1].0, "image_patches");
    assert_eq!(a_steps[1].uploads[1].2, vision_payload);
    assert_eq!(b_steps[1].uploads[1].2, vision_payload);

    // Prefill large boundary transferred byte-for-byte into pipeline_in_prefill_b1_t64.
    assert_eq!(
        b_steps[2].uploads.last().unwrap().0,
        "pipeline_in_prefill_b1_t64"
    );
    assert_eq!(b_steps[2].uploads.last().unwrap().2, prefill_boundary_bytes);

    // TerminalPrefill boundary transferred.
    assert_eq!(
        b_steps[3].uploads.last().unwrap().0,
        "pipeline_in_terminal_prefill_b1_t64"
    );
    assert_eq!(b_steps[3].uploads.last().unwrap().2, term_boundary_bytes);

    // Verify pipeline_pending uploaded to Stage A on each Decode step.
    let decode_pending = |step: &RecordedStep| -> Vec<i64> {
        let (_, offset, bytes) = step
            .uploads
            .iter()
            .find(|(name, _, _)| name == PIPELINE_PENDING_BUFFER)
            .expect("Decode step on Stage A must include pipeline_pending");
        assert_eq!(*offset, 0);
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    assert_eq!(decode_pending(&a_steps[5]), vec![101, -1, -1, -1]);
    assert_eq!(decode_pending(&a_steps[8]), vec![202, 303, -1, -1]);
    assert_eq!(decode_pending(&a_steps[11]), vec![-1, 505, -1, -1]);

    // Verify Stage B Decode boundary payloads match A's outputs.
    assert_eq!(b_steps[5].uploads.last().unwrap().2, decode1_boundary_bytes);
    assert_eq!(b_steps[8].uploads.last().unwrap().2, decode2_boundary_bytes);
    assert_eq!(
        b_steps[11].uploads.last().unwrap().2,
        decode3_boundary_bytes
    );

    // Non-Decode steps on Stage A never receive pipeline_pending.
    for idx in [0, 1, 2, 3, 4, 6, 7, 9, 10] {
        assert!(
            a_steps[idx]
                .uploads
                .iter()
                .all(|(name, _, _)| name != PIPELINE_PENDING_BUFFER)
        );
    }

    drop(a_steps);
    drop(b_steps);

    let down_shutdown = client.close();
    assert!(down_shutdown.drained);
    assert!(down_shutdown.error.is_none());

    let up_shutdown = server_handle.join().unwrap();
    assert!(up_shutdown.drained);
    assert!(up_shutdown.error.is_none());
}

#[test]
fn kv_page_migration_overlaps_both_stages_and_requires_both_completions() {
    for fail_local in [false, true] {
        exercise_migration_failure(fail_local);
    }
}

fn exercise_migration_failure(fail_local: bool) {
    let cache = Some(test_cache_geometry(128, 16));
    let (up, down) = pipeline_manifests(128, 64, 1024, cache);
    let up_meta = test_metadata("up-core", Some(8));
    let down_meta = test_metadata("down-core", Some(8));

    let mig_log = Arc::new(Mutex::new(Vec::new()));
    let fail_up_mig = Arc::new(AtomicBool::new(false));
    let fail_up_mig_srv = Arc::clone(&fail_up_mig);

    // Neither mock can complete its first copy until both have started.
    let (ready_a, wait_a) = std::sync::mpsc::channel();
    let (ready_b, wait_b) = std::sync::mpsc::channel();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let mig_log_srv = Arc::clone(&mig_log);

    let server_handle = thread::spawn(move || {
        let summary = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
        let mut backend = MockBackend::new(
            "A",
            up,
            Arc::new(Mutex::new(VecDeque::new())),
            Arc::new(Mutex::new(Vec::new())),
            mig_log_srv,
        );
        backend.fail_migration = fail_up_mig_srv;
        backend.migration_peer = Some((ready_a, wait_b));
        serve_upstream_on_listener(backend, listener, &test_secret(), &summary, &stop_srv)
    });

    let mut down_backend = MockBackend::new(
        "B",
        down,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::new(Mutex::new(Vec::new())),
        Arc::clone(&mig_log),
    );
    down_backend.migration_peer = Some((ready_b, wait_a));
    let fail_down_mig = Arc::clone(&down_backend.fail_migration);
    let mut client = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr,
            extra_connect_addrs: Vec::new(),
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
    )
    .unwrap();

    // Out-of-range page index or duplicate destination fails locally before touching the wire.
    assert!(client.migrate_kv_pages(&[(PageId(16), PageId(0))]).is_err());
    assert!(
        client
            .migrate_kv_pages(&[(PageId(10), PageId(2)), (PageId(11), PageId(2))])
            .is_err()
    );
    assert!(
        client
            .migrate_kv_pages(&[(PageId(10), PageId(2)), (PageId(2), PageId(4))])
            .is_err()
    );
    assert!(!client.is_poisoned());
    assert!(mig_log.lock().unwrap().is_empty());

    let pairs = vec![(PageId(10), PageId(2)), (PageId(11), PageId(3))];
    client.migrate_kv_pages(&pairs).unwrap();
    {
        let log = mig_log.lock().unwrap();
        assert_eq!(log.len(), 2);
        assert!(log.contains(&("A", pairs.clone())));
        assert!(log.contains(&("B", pairs.clone())));
    }

    // The successful side can finish copying. Its destination stays
    // uncommitted and a failed pair cannot run another step.
    fail_up_mig.store(!fail_local, Ordering::Relaxed);
    fail_down_mig.store(fail_local, Ordering::Relaxed);
    let failed = [(PageId(9), PageId(1))];
    let err = client.migrate_kv_pages(&failed).expect_err("migration must fail");
    assert!(err.to_string().contains("simulated KV migration failure"));
    assert!(client.is_poisoned());
    assert!(client.migrate_kv_pages(&pairs).is_err());
    {
        let log = mig_log.lock().unwrap();
        assert_eq!(log.len(), 3);
        assert_eq!(log[2], (if fail_local { "A" } else { "B" }, failed.to_vec()));
    }
    assert!(client.close().error.is_some());
    let up_shutdown = server_handle.join().unwrap();
    assert!(up_shutdown.drained);
    if !fail_local {
        assert!(up_shutdown.error.is_some());
    }
}

#[test]
fn upstream_device_error_poisons_downstream_and_halts_step() {
    let (up, down) = pipeline_manifests(128, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);

    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut err_records = empty_records();
    err_records[0] = active_record(1, Fence(1), 3, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: err_records,
        outputs: vec![],
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    let server_handle = thread::spawn(move || {
        let summary = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
        let backend = MockBackend::new(
            "A",
            up,
            up_outcomes,
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        serve_upstream_on_listener(backend, listener, &test_secret(), &summary, &stop_srv)
    });

    let down_backend = MockBackend::new(
        "B",
        down,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps),
        Arc::new(Mutex::new(Vec::new())),
    );
    let mut client = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr,
            extra_connect_addrs: Vec::new(),
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
    )
    .unwrap();

    let tok_bytes = [1u8; 16];
    let err = client
        .submit_step(
            G_INIT,
            &[Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &tok_bytes,
            }],
            true,
            true,
        )
        .expect_err("upstream device error must fail downstream submission");
    assert!(
        err.to_string().contains("device error"),
        "unexpected error: {err}"
    );
    assert!(client.is_poisoned());
    assert!(down_steps.lock().unwrap().is_empty());

    let _ = client.close();
    let up_shutdown = server_handle.join().unwrap();
    assert!(up_shutdown.drained);
    assert!(up_shutdown.error.is_some());
}

#[test]
fn protocol_overflow_replay_out_of_order_and_eof_fail_closed() {
    let cache = Some(test_cache_geometry(128, 16));
    let (up, down) = pipeline_manifests(128, 64, 1024, cache);
    let up_meta = test_metadata("up-core", Some(8));
    let down_meta = test_metadata("down-core", Some(8));

    let session_key = [0x5au8; 32];
    // Helper to build a raw STEP_REQ header for decode_and_validate_step_header tests.
    let build_step_header = |seq: u64,
                             graph_index: u32,
                             graph_name: &str,
                             uploads: &[(&str, u64, u64)],
                             dst_slot: Option<u8>|
     -> Vec<u8> {
        let mut h = Vec::new();
        h.extend_from_slice(&seq.to_le_bytes());
        h.extend_from_slice(&graph_index.to_le_bytes());
        h.extend_from_slice(&(graph_name.len() as u32).to_le_bytes());
        h.extend_from_slice(graph_name.as_bytes());
        h.extend_from_slice(&(uploads.len() as u32).to_le_bytes());
        for &(name, offset, len) in uploads {
            h.extend_from_slice(&(name.len() as u32).to_le_bytes());
            h.extend_from_slice(name.as_bytes());
            h.extend_from_slice(&offset.to_le_bytes());
            h.extend_from_slice(&len.to_le_bytes());
        }
        if let Some(slot) = dst_slot {
            h.push(1);
            h.push(slot);
        } else {
            h.push(0);
        }
        let mac = super::protocol::hmac_blake2b_256_bytes(
            &session_key,
            b"flare-stage-step-req-v1",
            &[&h],
        );
        h.extend_from_slice(&mac);
        h
    };

    // Out-of-order / replayed sequence rejected.
    let bad_seq = build_step_header(2, G_INIT as u32, "init", &[("tokens", 0, 16)], None);
    assert!(decode_and_validate_step_header(&bad_seq, &session_key, 1, &up).is_err());

    // Tampered destination slot or wrong session key rejected before accepting request (HFI-07).
    let mut signed_slot = build_step_header(1, G_INIT as u32, "init", &[("tokens", 0, 16)], Some(1));
    assert_eq!(
        decode_and_validate_step_header(&signed_slot, &session_key, 1, &up)
            .unwrap()
            .dst_slot,
        Some(1)
    );
    assert!(decode_and_validate_step_header(&signed_slot, &[0x7bu8; 32], 1, &up).is_err());
    let tamper_idx = signed_slot.len() - 33;
    signed_slot[tamper_idx] = 2; // tamper slot byte after signing
    assert!(decode_and_validate_step_header(&signed_slot, &session_key, 1, &up).is_err());

    // Graph name mismatch rejected.
    let bad_name = build_step_header(1, G_INIT as u32, "restore", &[("tokens", 0, 16)], None);
    assert!(decode_and_validate_step_header(&bad_name, &session_key, 1, &up).is_err());

    // Reserved input override rejected.
    let reserved = build_step_header(1, G_INIT as u32, "init", &[("frame_index", 0, 4)], None);
    assert!(decode_and_validate_step_header(&reserved, &session_key, 1, &up).is_err());

    // Offset + length overflow rejected.
    let overflow = build_step_header(1, G_INIT as u32, "init", &[("tokens", u64::MAX - 4, 8)], None);
    assert!(decode_and_validate_step_header(&overflow, &session_key, 1, &up).is_err());

    // Overlapping spans within the same buffer rejected.
    let overlap = build_step_header(
        1,
        G_INIT as u32,
        "init",
        &[("tokens", 0, 16), ("tokens", 8, 16)],
        None,
    );
    assert!(decode_and_validate_step_header(&overlap, &session_key, 1, &up).is_err());

    // Decode without pipeline_pending rejected; Prefill with pipeline_pending rejected.
    let no_pend = build_step_header(1, G_DECODE as u32, "decode_b4", &[("tokens", 0, 16)], None);
    assert!(decode_and_validate_step_header(&no_pend, &session_key, 1, &up).is_err());
    let stray_pend = build_step_header(
        1,
        G_PREFILL as u32,
        "prefill_b1_t64",
        &[("pipeline_pending", 0, (MAX_ACTIVE * 8) as u64)],
        None,
    );
    assert!(decode_and_validate_step_header(&stray_pend, &session_key, 1, &up).is_err());

    // KV migration decode rejects duplicate destination pages and out-of-range page IDs.
    let mut bad_mig = Vec::new();
    bad_mig.extend_from_slice(&1u64.to_le_bytes());
    bad_mig.extend_from_slice(&2u32.to_le_bytes());
    bad_mig.extend_from_slice(&4u32.to_le_bytes());
    bad_mig.extend_from_slice(&1u32.to_le_bytes());
    bad_mig.extend_from_slice(&5u32.to_le_bytes());
    bad_mig.extend_from_slice(&1u32.to_le_bytes());
    assert!(decode_migrate_kv_request(&bad_mig, 1, Some(16)).is_err());
    bad_mig[24..28].copy_from_slice(&4u32.to_le_bytes());
    assert!(decode_migrate_kv_request(&bad_mig, 1, Some(16)).is_err());
    bad_mig[24..28].copy_from_slice(&2u32.to_le_bytes());
    assert!(decode_migrate_kv_request(&bad_mig, 1, Some(16)).is_ok());

    // Oversized frame header over live TCP is rejected before allocation.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let up_sum = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let down_sum = StageSummary::from_manifest(&down, StageRole::Downstream, &down_meta).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let up_sum_srv = up_sum.clone();
    let up_srv = up.clone();
    let srv = thread::spawn(move || {
        let backend = MockBackend::new(
            "A",
            up_srv,
            Arc::new(Mutex::new(VecDeque::new())),
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        serve_upstream_on_listener(backend, listener, &test_secret(), &up_sum_srv, &stop_srv)
    });
    let stream = TcpStream::connect(addr).unwrap();
    let mut ch = StageChannel::new(stream).unwrap();
    ch.handshake_downstream(&test_secret(), &down_sum).unwrap();
    // Drop connection without sending DRAIN_REQ; upstream must fail closed.
    drop(ch);
    let shutdown = srv.join().unwrap();
    assert!(shutdown.drained);
    assert!(
        shutdown
            .error
            .as_ref()
            .unwrap()
            .to_string()
            .contains("closed connection before drain")
    );

    // Test oversized header rejection and mismatched STEP_OK boundary directly on StageChannel.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let writer_thread = thread::spawn(move || {
        let (mut raw, _) = listener.accept().unwrap();
        let mut bad_frame = [0u8; 5];
        bad_frame[0] = TAG_STEP_REQ;
        bad_frame[1..5].copy_from_slice(&u32::MAX.to_le_bytes());
        raw.write_all(&bad_frame).unwrap();
    });
    let mut rx_ch = StageChannel::new(TcpStream::connect(addr).unwrap()).unwrap();
    let err = rx_ch
        .recv_request_header_or_stop(&AtomicBool::new(false))
        .expect_err("oversized header must be rejected before allocation");
    assert!(err.to_string().contains("exceeds limit"));
    writer_thread.join().unwrap();

    // Test mismatched boundary size in STEP_OK rejected before reading bulk payload.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let writer_thread = thread::spawn(move || {
        let (mut raw, _) = listener.accept().unwrap();
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&1u64.to_le_bytes());
        hdr.extend_from_slice(&(G_DECODE as u32).to_le_bytes());
        hdr.extend_from_slice(&42u64.to_le_bytes()); // upstream service time
        hdr.extend_from_slice(&21u64.to_le_bytes()); // upstream GPU time
        hdr.push(1u8); // has_boundary
        let name = "pipeline_out_decode_b4";
        hdr.extend_from_slice(&(name.len() as u32).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.push(7u8); // Bfloat16
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&(MAX_ACTIVE as u64).to_le_bytes());
        hdr.extend_from_slice(&64u64.to_le_bytes());
        hdr.extend_from_slice(&999999u64.to_le_bytes()); // wrong byte count!
        let mut frame = vec![TAG_STEP_OK];
        frame.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        frame.extend_from_slice(&hdr);
        raw.write_all(&frame).unwrap();
    });
    let mut rx_ch = StageChannel::new(TcpStream::connect(addr).unwrap()).unwrap();
    let expected = BufferSpec {
        name: "pipeline_out_decode_b4".into(),
        dtype: Dtype::Bfloat16,
        shape: vec![MAX_ACTIVE, 64],
        nbytes: MAX_ACTIVE * 64 * 2,
    };
    let mut dst = Vec::new();
    let err = rx_ch
        .recv_step_ok(1, G_DECODE, Some(&expected), &mut dst)
        .expect_err("mismatched boundary byte count must fail");
    assert!(err.to_string().contains("boundary metadata mismatch"));
    assert!(dst.is_empty());
    writer_thread.join().unwrap();
}

#[test]
fn session_key_binds_the_exact_ordered_core_pair() {
    let key = test_secret();
    let a = "ac".repeat(32);
    let b = "70".repeat(32);
    assert!(key.for_pair(&a, &a).is_err());
    assert!(key.for_pair(&a, "").is_err());
    let tag = |up: &str, down: &str| key.for_pair(up, down).unwrap().mac(b"test", &[]);
    assert_eq!(tag(&a, &b), tag(&a.to_uppercase(), &b));
    assert_ne!(tag(&a, &b), tag(&b, &a));
    assert_ne!(tag(&a, &b), tag(&a, &"01".repeat(32)));
}

#[test]
fn decode_payload_covers_unpartitioned_frames_and_both_ends_of_the_slot_mask() {
    let tokens: Vec<i64> = (0..64).collect();
    let mut bytes = Vec::new();
    for mask in [0, 1, 1 << 63, (1 << 63) | 1, u64::MAX] {
        encode_pending_tokens(&tokens, mask, &mut bytes);
        assert_eq!(bytes.len(), 64 * 8);
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            let token = i64::from_le_bytes(chunk.try_into().unwrap());
            let selected = mask == 0 || mask == u64::MAX
                || (index == 0 && mask & 1 != 0)
                || (index == 63 && mask >> 63 != 0);
            assert_eq!(token, if selected { index as i64 } else { -1 });
        }
    }
}

#[test]
fn paired_decode_keeps_disjoint_slots_and_returns_each_sample_to_its_owner() {
    run_disjoint_decode(false);
}

#[test]
fn paired_decode_can_follow_a_middle_chunk_for_another_slot() {
    run_disjoint_decode(true);
}

fn run_disjoint_decode(with_prefill: bool) {
    let cols = 64;
    let (up, down) = pipeline_manifests(64, cols, 128, Some(test_cache_geometry(128, 16)));
    let up_steps = Arc::new(Mutex::new(Vec::new()));
    let mut a = VecDeque::new();
    let mut b = VecDeque::new();
    let prompt = |fence| {
        let mut records = empty_records();
        records[2] = active_record(1, Fence(fence), 1, -1);
        let send = MockOutcome {
            records: records.clone(),
            outputs: vec![BufferReadback {
                buffer_name: format!("{PIPELINE_OUT_PREFIX}prefill_b1_t64"),
                dtype: Dtype::Bfloat16,
                shape: vec![1, cols],
                bytes: vec![0; cols * 2],
            }],
        };
        (send, MockOutcome { records, outputs: vec![] })
    };
    if with_prefill {
        let (send, recv) = prompt(1);
        a.push_back(send);
        b.push_back(recv);
    }
    for (turn, slot) in [0, 1, 0].into_iter().enumerate() {
        let mut records = empty_records();
        records[slot] = active_record(1, Fence(turn as u64 + 1 + u64::from(with_prefill)), 1, 150 + turn as i64);
        a.push_back(MockOutcome {
            records: records.clone(),
            outputs: vec![BufferReadback {
                buffer_name: format!("{PIPELINE_OUT_PREFIX}decode_b4"),
                dtype: Dtype::Bfloat16,
                shape: vec![MAX_ACTIVE, cols],
                bytes: vec![turn as u8; MAX_ACTIVE * cols * 2],
            }],
        });
        b.push_back(MockOutcome { records, outputs: vec![] });
    }
    if with_prefill {
        let (send, recv) = prompt(5);
        a.push_back(send);
        b.push_back(recv);
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let steps = Arc::clone(&up_steps);
    let worker = thread::spawn(move || {
        let summary = StageSummary::from_manifest(
            &up, StageRole::Upstream, &test_metadata("up-core", Some(8)),
        ).unwrap();
        let backend = MockBackend::new("A", up, Arc::new(Mutex::new(a)), steps, Default::default());
        serve_upstream_on_listener(backend, listener, &test_secret(), &summary, &AtomicBool::new(false))
    });
    let backend = MockBackend::new(
        "B", down, Arc::new(Mutex::new(b)), Default::default(), Default::default(),
    );
    let mut client = StageClient::connect(backend, &StageDownstreamConfig {
        connect_addr: addr,
        extra_connect_addrs: Vec::new(),
        rdma: StageRdmaConfig::default(),
        p2p: StageP2pConfig::default(),
        secret: test_secret(),
        metadata: test_metadata("down-core", Some(8)),
        decode_batch: Some(1),
        prefill_slice: std::num::NonZeroUsize::new(512),
        migration_pages: std::num::NonZeroUsize::new(64),
        split_from: std::num::NonZeroUsize::new(2),
    }).unwrap();
    assert_eq!(client.prefill_slice.unwrap().get(), 512);
    assert_eq!(client.split_from.unwrap().get(), 2);
    client.pending_tokens[..2].copy_from_slice(&[50, 51]);
    client.slot_generations[..2].fill(1);
    let tok = [Upload { buffer: "tokens", offset: 0, bytes: &[0; 16] }];
    assert!(!client.can_submit_with_slots(G_DECODE, false, false, 3));
    assert!(!client.can_submit_with_slots(G_DECODE, false, false, 16));
    assert!(!client.can_submit_with_slots(G_PREFILL, false, false, 1));
    let middle = with_prefill.then(|| {
        let fence = client.submit_step(G_PREFILL, &tok, false, false).unwrap().unwrap();
        assert!(!client.can_submit_with_slots(G_DECODE, false, false, 0));
        assert!(!client.can_submit_with_slots(G_DECODE, true, false, 1));
        fence
    });
    let a = client.submit_with_slots(G_DECODE, &tok, false, false, 1).unwrap().unwrap();
    if let Some(fence) = middle {
        assert_eq!(client.poll().unwrap().unwrap().fence, fence);
        assert_eq!(client.pending_tokens(), &[50, 51, -1, -1]);
    }
    assert!(client.submit_with_slots(G_DECODE, &tok, false, false, 1).unwrap().is_none());
    assert!(!client.can_submit_with_slots(G_DECODE, true, true, 2));
    assert!(!client.can_submit_with_slots(G_DECODE, false, false, 0));
    // A middle chunk never consumes the downstream sample. A terminal
    // step, a barrier or an untracked decode must still wait.
    assert!(client.can_submit_with_slots(G_PREFILL, false, false, 0));
    assert!(!client.can_submit_with_slots(G_PREFILL, true, false, 0));
    assert!(!client.can_submit_with_slots(G_PREFILL, false, true, 0));
    assert!(!client.can_submit_with_slots(G_TERMINAL_PREFILL, false, false, 0));
    let b = client.submit_with_slots(G_DECODE, &tok, false, false, 2).unwrap().unwrap();
    assert_eq!(client.poll().unwrap().unwrap().fence, a);
    assert_eq!(&client.pending_tokens()[..2], &[150, 51]);
    assert!(!client.can_submit_with_slots(G_DECODE, false, false, 2));
    let c = client.submit_with_slots(G_DECODE, &tok, false, false, 1).unwrap().unwrap();
    assert_eq!(client.poll().unwrap().unwrap().fence, b);
    assert_eq!(&client.pending_tokens()[..2], &[150, 151]);
    let last = with_prefill.then(|| {
        client.submit_step(G_PREFILL, &tok, false, false).unwrap().unwrap()
    });
    assert_eq!(client.poll().unwrap().unwrap().fence, c);
    assert_eq!(&client.pending_tokens()[..2], &[152, 151]);
    if let Some(fence) = last {
        assert_eq!(client.poll().unwrap().unwrap().fence, fence);
        assert_eq!(&client.pending_tokens()[..2], &[152, 151]);
    }
    assert!(client.close().error.is_none());
    assert!(worker.join().unwrap().error.is_none());
    let steps = up_steps.lock().unwrap();
    let skip = usize::from(with_prefill);
    let log = &steps[skip..steps.len() - skip];
    assert_eq!(log.len(), 3);
    for (frame, (slot, expected)) in log.iter().zip([(0, 50), (1, 51), (0, 150)]) {
        let (_, _, bytes) = frame.uploads.iter().find(|(key, _, _)| key == PIPELINE_PENDING_BUFFER).unwrap();
        assert_eq!(bytes.len(), 4 * 8);
        for (index, chunk) in bytes.chunks_exact(8).enumerate() {
            let token = i64::from_le_bytes(chunk.try_into().unwrap());
            assert_eq!(token, if slot == index { expected } else { -1 });
        }
    }
}


#[test]
fn startup_retry_handles_a_late_listener_with_one_time_budget() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mut attempts = Vec::new();
    let stream = connect_before_deadline(HANDSHAKE_TIMEOUT, |remaining| {
        attempts.push(remaining);
        if attempts.len() == 1 {
            return Err(std::io::ErrorKind::ConnectionRefused.into());
        }
        TcpStream::connect_timeout(&addr, remaining)
    })
    .unwrap();
    assert_eq!(stream.peer_addr().unwrap(), addr);
    assert_eq!(attempts.len(), 2);
    assert!(attempts[0] > attempts[1]);
}

#[test]
fn startup_retry_rejects_permanent_errors_and_expired_budgets() {
    use std::io::ErrorKind;

    let mut attempts = 0;
    let err = connect_before_deadline(HANDSHAKE_TIMEOUT, |_| {
        attempts += 1;
        Err(ErrorKind::PermissionDenied.into())
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::PermissionDenied);
    assert_eq!(attempts, 1);
    let err = connect_before_deadline(Duration::ZERO, |_| panic!("no budget")).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::TimedOut);
    let err = connect_before_deadline(Duration::from_millis(1), |_| {
        Err(ErrorKind::ConnectionRefused.into())
    })
    .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::ConnectionRefused | ErrorKind::TimedOut));
}

#[test]
fn stage_transport_reuses_storage_and_reads_only_the_current_payload() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let sizes = [131072, 0, 32, 131072];
    let peer = thread::spawn(move || {
        let mut tx = StageChannel::new(listener.accept().unwrap().0).unwrap();
        for (i, size) in sizes.into_iter().enumerate() {
            let data = (size > 0).then(|| BufferReadback {
                buffer_name: "pipeline_out_test".into(),
                dtype: Dtype::Bfloat16,
                shape: vec![size / 2],
                bytes: vec![i as u8 + 1; size],
            });
            tx.send_step_ok(i as u64, i, 100 + i as u64, data.as_ref()).unwrap();
        }
    });
    let mut rx = StageChannel::new(TcpStream::connect(addr).unwrap()).unwrap();
    let mut buffer = Vec::new();
    for (i, size) in sizes.into_iter().enumerate() {
        let spec = (size > 0).then(|| BufferSpec {
            name: "pipeline_out_test".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![size / 2],
            nbytes: size,
        });
        let timing = rx.recv_step_ok(i as u64, i, spec.as_ref(), &mut buffer).unwrap();
        assert_eq!(timing.upstream_ns, 100 + i as u64);
        assert_eq!(timing.boundary_bytes, size);
        assert_eq!(buffer.len(), sizes[0]);
        assert!(buffer[..size].iter().all(|&v| v == i as u8 + 1));
        if size < sizes[0] {
            assert_eq!(buffer[size], 1);
        }
    }
    peer.join().unwrap();
}

#[test]
fn stage_transport_rejects_legacy_step_layout_during_handshake() {
    let (up, down) = pipeline_manifests(128, 64, 1024, Some(test_cache_geometry(128, 16)));
    let meta = test_metadata("up-core", Some(8));
    let up_summary = StageSummary::from_manifest(&up, StageRole::Upstream, &meta).unwrap();
    let down_summary =
        StageSummary::from_manifest(&down, StageRole::Downstream, &test_metadata("down-core", Some(8)))
            .unwrap();

    // 1. Downstream advertising legacy protocol versions (v2 and unauthenticated v4) must be
    //    rejected at handshake before resource setup (R07).
    for legacy_ver in [2u32, 4u32] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let legacy = thread::spawn(move || {
            let mut tx = StageChannel::new(TcpStream::connect(addr).unwrap()).unwrap();
            let mut body = b"FLRPIPE1".to_vec();
            body.extend_from_slice(&legacy_ver.to_le_bytes());
            tx.send_control(TAG_HELLO_CLIENT, &body).unwrap();
        });
        let mut rx = StageChannel::new(listener.accept().unwrap().0).unwrap();
        let err = rx
            .handshake_upstream_with_nonce(&test_secret(), &up_summary, [0x22; 32])
            .expect_err("legacy downstream version must fail handshake");
        assert!(
            err.to_string()
                .contains(&format!("unsupported downstream pipeline protocol version {legacy_ver}"))
        );
        legacy.join().unwrap();
    }

    // 2. Upstream advertising legacy v4 protocol must be rejected by v5 downstream at handshake
    //    before negotiating data-plane resources (R07).
    let listener_rev = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr_rev = listener_rev.local_addr().unwrap();
    let legacy_srv = thread::spawn(move || {
        let mut server_ch = StageChannel::new(listener_rev.accept().unwrap().0).unwrap();
        let (tag, _) = server_ch.recv_control(Duration::from_secs(5)).unwrap();
        assert_eq!(tag, TAG_HELLO_CLIENT);
        let mut reply = b"FLRPIPE1".to_vec();
        reply.extend_from_slice(&4u32.to_le_bytes());
        server_ch.send_control(TAG_HELLO_SERVER, &reply).unwrap();
    });
    let mut client_ch = StageChannel::new(TcpStream::connect(addr_rev).unwrap()).unwrap();
    let err = client_ch
        .handshake_downstream_with_nonce(&test_secret(), &down_summary, [0x11; 32])
        .expect_err("legacy v4 upstream must fail downstream handshake");
    assert!(
        err.to_string()
            .contains("unsupported upstream pipeline protocol version 4")
    );
    legacy_srv.join().unwrap();
}


#[test]
fn stage_slice_needs_a_usable_middle_chunk() {
    let (_, mut down) = pipeline_manifests(64, 64, 128, Some(test_cache_geometry(128, 16)));
    assert!(has_prefill_slice(&down, 64));
    assert!(!has_prefill_slice(&down, 63));
    let mut short = down.graphs[G_PREFILL].clone();
    short.token_capacity = 16;
    down.graphs.push(short);
    assert!(!has_prefill_slice(&down, 16));
    down.graphs.remove(G_TERMINAL_PREFILL);
    assert!(has_prefill_slice(&down, 16));
}

#[test]
fn stage_timing_propagates_upstream_gpu_and_wire_durations() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let size = 65536usize;
    let peer = thread::spawn(move || {
        let mut tx = StageChannel::new(listener.accept().unwrap().0).unwrap();
        let data = BufferReadback {
            buffer_name: "pipeline_out_test".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![size / 2],
            bytes: vec![0x5a; size],
        };
        tx.send_step_ok_with_gpu(1, 0, 5_000_000, 3_250_000, Some(&data))
            .unwrap();
    });
    let mut rx = StageChannel::new(TcpStream::connect(addr).unwrap()).unwrap();
    let mut buffer = Vec::new();
    let spec = BufferSpec {
        name: "pipeline_out_test".into(),
        dtype: Dtype::Bfloat16,
        shape: vec![size / 2],
        nbytes: size,
    };
    let timing = rx.recv_step_ok(1, 0, Some(&spec), &mut buffer).unwrap();
    assert_eq!(timing.upstream_ns, 5_000_000);
    assert_eq!(timing.upstream_gpu_ns, 3_250_000);
    assert_eq!(timing.wire_ns, timing.boundary_read_ns);
    assert_eq!(timing.boundary_bytes, size);
    assert!(timing.wire_ns > 0);
    peer.join().unwrap();

    // HFI-21: Target buffer allocation/mlock/page-fault delay inside `BoundaryTarget::as_mut_for_write`
    // MUST happen before the `wire_ns` clock starts.
    struct SlowAllocTarget {
        inner: Vec<u8>,
        alloc_delay: Duration,
    }
    impl protocol::BoundaryTarget for SlowAllocTarget {
        fn as_mut_for_write(&mut self, data_len: usize) -> Result<&mut [u8]> {
            thread::sleep(self.alloc_delay);
            protocol::BoundaryTarget::as_mut_for_write(&mut self.inner, data_len)
        }
        #[cfg(feature = "roce")]
        fn as_boundary_buffer_mut(&mut self) -> Option<&mut super::numa::BoundaryBuffer> {
            None
        }
    }
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let peer2 = thread::spawn(move || {
        let mut tx = StageChannel::new(listener2.accept().unwrap().0).unwrap();
        let data = BufferReadback {
            buffer_name: "pipeline_out_test".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![size / 2],
            bytes: vec![0x5b; size],
        };
        tx.send_step_ok_with_gpu(1, 0, 1000, 500, Some(&data)).unwrap();
    });
    let mut rx2 = StageChannel::new(TcpStream::connect(addr2).unwrap()).unwrap();
    let mut slow_target = SlowAllocTarget {
        inner: Vec::new(),
        alloc_delay: Duration::from_millis(80),
    };
    let t2 = rx2
        .recv_step_ok(1, 0, Some(&spec), &mut slow_target)
        .unwrap();
    assert!(
        t2.wire_ns < 40_000_000,
        "wire_ns ({}) included 80ms buffer allocation time",
        t2.wire_ns
    );
    peer2.join().unwrap();
}

#[test]
fn parse_stage_addrs_supports_single_and_multi_rail_endpoints() {
    let single = super::parse_stage_addrs("10.210.0.120:19924", false).unwrap();
    assert_eq!(single, vec!["10.210.0.120:19924".parse().unwrap()]);

    let dual =
        super::parse_stage_addrs("10.210.0.120:19924, 10.210.1.120:19925", false).unwrap();
    assert_eq!(
        dual,
        vec![
            "10.210.0.120:19924".parse().unwrap(),
            "10.210.1.120:19925".parse().unwrap(),
        ]
    );

    assert!(super::parse_stage_addrs("10.210.0.120:19924,10.210.0.120:19924", false).is_err());
    assert!(super::parse_stage_addrs("10.210.0.120:19924,", false).is_err());
    assert!(super::parse_stage_addrs("", false).is_err());
}

#[test]
fn dual_rail_tcp_transfers_large_payload_in_parallel_and_fails_closed() {
    // 1. Exact STRIPE_THRESHOLD_BYTES (262_144 = 131_072 BF16 elems) MUST stripe evenly across
    //    both TCP rails, while small decode stays on rail 0 only (R18 / HFI-20).
    let prefill_elems = 131_072; // 262_144 bytes == STRIPE_THRESHOLD_BYTES
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let primary_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let extra_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr0 = primary_listener.local_addr().unwrap();
    let addr1 = extra_listener.local_addr().unwrap();

    let boundary_bytes = prefill_elems * 2;
    assert_eq!(boundary_bytes, 262_144);
    let payload_pattern: Vec<u8> = (0..boundary_bytes)
        .map(|i| ((i.wrapping_mul(31) ^ (i >> 9)) & 0xff) as u8)
        .collect();
    let expected_pattern = payload_pattern.clone();

    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut records = empty_records();
    records[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: payload_pattern,
        }],
    });
    let mut dec_records = empty_records();
    dec_records[0] = active_record(1, Fence(2), 2, 777);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: dec_records,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_decode_b4".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![MAX_ACTIVE, 64],
            bytes: vec![0x3c; MAX_ACTIVE * 64 * 2],
        }],
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let up_steps = Arc::new(Mutex::new(Vec::new()));
    let summary_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let server_handle = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, up_steps, Default::default());
        let rdma_cfg = StageRdmaConfig::default();
        serve_upstream_on_listeners(
            backend,
            primary_listener,
            vec![extra_listener],
            &rdma_cfg,
            &test_secret(),
            &summary_up,
            &stop_srv,
        )
    });

    let down_backend = MockBackend::new(
        "B",
        down,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr0,
            extra_connect_addrs: vec![addr1],
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta.clone(),
        },
    )
    .unwrap();

    let tok_bytes = [7u8; 16];
    let uploads = [Upload {
        buffer: "tokens",
        offset: 0,
        bytes: &tok_bytes,
    }];
    let f1 = client.submit_step(G_PREFILL, &uploads, false, false).unwrap().unwrap();
    let prefill_timing = client.last_stage_timing().unwrap();
    assert_eq!(prefill_timing.boundary_bytes, boundary_bytes);
    assert!(prefill_timing.wire_ns > 0);
    let (_tx_prefill, rx_prefill) = client.tcp_rail_transfer_counts().unwrap();
    assert_eq!(
        rx_prefill,
        vec![131_072, 131_072],
        "exact 262_144-byte threshold must split evenly across both TCP rails (R18)"
    );
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);

    let f2 = client.submit_step(G_DECODE, &uploads, false, false).unwrap().unwrap();
    let decode_bytes = (MAX_ACTIVE * 64 * 2) as u64;
    let (_tx_decode, rx_decode) = client.tcp_rail_transfer_counts().unwrap();
    assert_eq!(
        rx_decode,
        vec![131_072 + decode_bytes, 131_072],
        "small decode boundary must use rail 0 only with 0 bytes on rail 1 (HFI-20)"
    );
    assert_eq!(client.poll().unwrap().unwrap().fence, f2);

    assert!(client.close().error.is_none());
    assert!(server_handle.join().unwrap().error.is_none());

    let recorded = down_steps.lock().unwrap();
    let prefill_rx = recorded[0]
        .uploads
        .iter()
        .find(|(name, _, _)| name == "pipeline_in_prefill_b1_t64")
        .expect("downstream prefill boundary upload");
    assert_eq!(prefill_rx.2, expected_pattern);

    // 2. One BF16 element below threshold (262_142 = 131_071 BF16 elems) MUST transfer all
    //    262_142 bytes on rail 0 and 0 bytes on rail 1 while reconstructing exact bytes (R18).
    let below_elems = 131_071;
    let below_bytes = below_elems * 2;
    assert_eq!(below_bytes, 262_142);
    let (up_b, down_b) = pipeline_manifests(below_elems, 64, 1024, None);
    let below_pattern: Vec<u8> = (0..below_bytes)
        .map(|i| ((i.wrapping_mul(19) ^ (i >> 5)) & 0xff) as u8)
        .collect();
    let below_expected = below_pattern.clone();
    let up_out_b = Arc::new(Mutex::new(VecDeque::new()));
    let mut rec_b = empty_records();
    rec_b[0] = active_record(1, Fence(1), 0, -1);
    up_out_b.lock().unwrap().push_back(MockOutcome {
        records: rec_b,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, below_elems],
            bytes: below_pattern,
        }],
    });
    let lb0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let lb1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let ab0 = lb0.local_addr().unwrap();
    let ab1 = lb1.local_addr().unwrap();
    let stop_b = Arc::new(AtomicBool::new(false));
    let stop_b_srv = Arc::clone(&stop_b);
    let sum_b = StageSummary::from_manifest(&up_b, StageRole::Upstream, &up_meta).unwrap();
    let srv_b = thread::spawn(move || {
        let backend = MockBackend::new("A", up_b, up_out_b, Default::default(), Default::default());
        let rdma_cfg = StageRdmaConfig::default();
        serve_upstream_on_listeners(
            backend,
            lb0,
            vec![lb1],
            &rdma_cfg,
            &test_secret(),
            &sum_b,
            &stop_b_srv,
        )
    });
    let down_steps_b = Arc::new(Mutex::new(Vec::new()));
    let down_back_b = MockBackend::new(
        "B",
        down_b,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps_b),
        Default::default(),
    );
    let mut client_b = StageClient::connect(
        down_back_b,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: ab0,
            extra_connect_addrs: vec![ab1],
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta.clone(),
        },
    )
    .unwrap();
    let fb = client_b.submit_step(G_PREFILL, &uploads, false, false).unwrap().unwrap();
    let (_tx_below, rx_below) = client_b.tcp_rail_transfer_counts().unwrap();
    assert_eq!(
        rx_below,
        vec![262_142, 0],
        "262_142 bytes (1 BF16 element below threshold) must stay on rail 0 only (R18)"
    );
    assert_eq!(client_b.poll().unwrap().unwrap().fence, fb);
    assert!(client_b.close().error.is_none());
    assert!(srv_b.join().unwrap().error.is_none());
    assert_eq!(
        down_steps_b.lock().unwrap()[0]
            .uploads
            .iter()
            .find(|(name, _, _)| name == "pipeline_in_prefill_b1_t64")
            .unwrap()
            .2,
        below_expected
    );

    // Rail count mismatch between upstream and downstream must fail closed at connect.
    let (up2, down2) = pipeline_manifests(128, 64, 1024, None);
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let stop2 = Arc::new(AtomicBool::new(false));
    let summary2 = StageSummary::from_manifest(&up2, StageRole::Upstream, &up_meta).unwrap();
    let srv2 = thread::spawn(move || {
        let backend = MockBackend::new("A", up2, Default::default(), Default::default(), Default::default());
        let rdma_cfg = StageRdmaConfig::default();
        serve_upstream_on_listeners(backend, l0, vec![l1], &rdma_cfg, &test_secret(), &summary2, &stop2)
    });
    let down_b2 = MockBackend::new("B", down2, Default::default(), Default::default(), Default::default());
    let mismatch_err = StageClient::connect(
        down_b2,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a0,
            extra_connect_addrs: Vec::new(),
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
    )
    .err()
    .expect("rail count mismatch must fail handshake/setup");
    assert!(
        mismatch_err.to_string().contains("rail"),
        "unexpected error: {mismatch_err}"
    );
    assert!(srv2.join().unwrap().error.is_some());
}

#[cfg(feature = "roce")]
#[test]
fn roce_dual_rail_transfers_boundary_with_imm_and_pre_registered_mrs() {
    use super::rdma::testing::MockStageRdmaFabric;
    let prefill_elems = 256 * 1024; // 512 KiB BF16 -> above RDMA threshold
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let fabric = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
    let rdma_on = StageRdmaConfig {
        mode: StageRdmaMode::On,
        ..Default::default()
    };

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr0 = l0.local_addr().unwrap();
    let boundary_bytes = prefill_elems * 2;
    let payload_1: Vec<u8> = (0..boundary_bytes)
        .map(|i| ((i.wrapping_mul(17) ^ (i >> 7)) & 0xff) as u8)
        .collect();
    let payload_2: Vec<u8> = (0..boundary_bytes)
        .map(|i| ((i.wrapping_mul(53) ^ (i >> 5)) & 0xff) as u8)
        .collect();
    let exp_1 = payload_1.clone();
    let exp_2 = payload_2.clone();

    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut r1 = empty_records();
    r1[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: r1,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: payload_1,
        }],
    });
    let mut r2 = empty_records();
    r2[0] = active_record(1, Fence(2), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: r2,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: payload_2,
        }],
    });

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let summary_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let fabric_srv = Arc::clone(&fabric);
    let rdma_srv = rdma_on.clone();
    let server_handle = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            l0,
            Vec::new(),
            &rdma_srv,
            &test_secret(),
            &summary_up,
            &stop_srv,
            fabric_srv,
        )
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let down_backend = MockBackend::new(
        "B",
        down,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect_with_rdma(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: addr0,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on,
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
        fabric.clone(),
    )
    .unwrap();

    let reg_after_connect = fabric.mr_registrations();
    assert!(reg_after_connect > 0, "MRs must be pre-registered once at connect");

    let tok_bytes = [3u8; 16];
    let uploads = [Upload {
        buffer: "tokens",
        offset: 0,
        bytes: &tok_bytes,
    }];
    let f1 = client.submit_step(G_PREFILL, &uploads, false, false).unwrap().unwrap();
    assert_eq!(client.last_stage_timing().unwrap().boundary_bytes, boundary_bytes);
    let f2 = client.submit_step(G_PREFILL, &uploads, false, false).unwrap().unwrap();
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);
    assert_eq!(client.poll().unwrap().unwrap().fence, f2);
    assert_eq!(
        fabric.mr_registrations(),
        reg_after_connect,
        "per-step RDMA transfers must reuse pre-registered MRs"
    );
    assert!(fabric.rdma_write_imm_count() >= 4, "2 rails x 2 steps");

    assert!(client.close().error.is_none());
    assert!(server_handle.join().unwrap().error.is_none());

    let recorded = down_steps.lock().unwrap();
    let got_1 = recorded[0].uploads.iter().find(|u| u.0 == "pipeline_in_prefill_b1_t64").unwrap();
    let got_2 = recorded[1].uploads.iter().find(|u| u.0 == "pipeline_in_prefill_b1_t64").unwrap();
    assert_eq!(got_1.2, exp_1);
    assert_eq!(got_2.2, exp_2);
}

#[cfg(feature = "roce")]
#[test]
fn roce_falls_back_cleanly_to_striped_tcp_when_hca_unavailable() {
    use super::rdma::testing::MockStageRdmaFabric;
    let prefill_elems = 256 * 1024;
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let fabric = Arc::new(MockStageRdmaFabric::unavailable());
    let rdma_on = StageRdmaConfig {
        mode: StageRdmaMode::On,
        ..Default::default()
    };

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let a1 = l1.local_addr().unwrap();

    let payload: Vec<u8> = (0..(prefill_elems * 2)).map(|i| (i & 0xff) as u8).collect();
    let expected = payload.clone();
    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut r1 = empty_records();
    r1[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: r1,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: payload,
        }],
    });

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let summary_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let fabric_srv = Arc::clone(&fabric);
    let rdma_srv = rdma_on.clone();
    let server_handle = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            l0,
            vec![l1],
            &rdma_srv,
            &test_secret(),
            &summary_up,
            &stop_srv,
            fabric_srv,
        )
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let down_backend = MockBackend::new(
        "B",
        down,
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect_with_rdma(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a0,
            extra_connect_addrs: vec![a1],
            rdma: rdma_on,
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
        fabric.clone(),
    )
    .unwrap();
    let f1 = client
        .submit_step(G_PREFILL, &[Upload { buffer: "tokens", offset: 0, bytes: &[1u8; 16] }], false, false)
        .unwrap()
        .unwrap();
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);
    assert!(client.close().error.is_none());
    assert!(server_handle.join().unwrap().error.is_none());
    assert_eq!(fabric.rdma_write_imm_count(), 0);
    let recorded = down_steps.lock().unwrap();
    assert_eq!(
        recorded[0].uploads.iter().find(|u| u.0 == "pipeline_in_prefill_b1_t64").unwrap().2,
        expected
    );
}

#[cfg(feature = "roce")]
#[test]
fn roce_slot_slabs_survive_client_drop_until_retained_channel_drops_and_report_teardown_failure() {
    use super::rdma::testing::MockStageRdmaFabric;
    let prefill_elems = 256 * 1024;
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    // R10: Share QP/MR/CQ directory between upstream and downstream so A genuinely connects both
    // rails and B posts recvs on rail 0 before failing `connect_qp` specifically on rail 1 ("mlx5_1").
    let (fabric_up, fabric_down) = MockStageRdmaFabric::dual_rail_rocev2_pair();
    fabric_down.fail_connect_qp_on_dev("mlx5_1");
    let rdma_on = StageRdmaConfig {
        mode: StageRdmaMode::On,
        ..Default::default()
    };

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let payload: Vec<u8> = (0..(prefill_elems * 2)).map(|i| ((i * 13) & 0xff) as u8).collect();
    let expected = payload.clone();
    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut r1 = empty_records();
    r1[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records: r1,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: payload,
        }],
    });

    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let summary_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let f_up_srv = Arc::clone(&fabric_up);
    let rdma_srv = rdma_on.clone();
    let srv = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            l0,
            Vec::new(),
            &rdma_srv,
            &test_secret(),
            &summary_up,
            &stop_srv,
            f_up_srv,
        )
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let down_backend = MockBackend::new(
        "B",
        down.clone(),
        Arc::new(Mutex::new(VecDeque::new())),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect_with_rdma(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a0,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on.clone(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta.clone(),
        },
        fabric_down.clone(),
    )
    .unwrap();
    assert_eq!(fabric_up.connect_calls(), 2);
    assert_eq!(fabric_down.recv_posts_on_qp_index(0), 16);
    assert_eq!(fabric_down.active_handles(), (0, 0, 0));
    assert_eq!(fabric_down.active_hcas(), 0);
    let f1 = client
        .submit_step(G_PREFILL, &[Upload { buffer: "tokens", offset: 0, bytes: &[2u8; 16] }], false, false)
        .unwrap()
        .unwrap();
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);
    // Once upstream serves the TCP step, it has processed `TAG_DATA_SETUP_CONFIRM(false)` and
    // torn down all RDMA TX handles cleanly before closing.
    assert_eq!(fabric_up.active_handles(), (0, 0, 0));
    assert_eq!(fabric_up.active_hcas(), 0);
    assert_eq!(fabric_up.rdma_write_imm_count(), 0);
    let down_shutdown = client.close();
    assert!(down_shutdown.drained && down_shutdown.error.is_none());
    let up_shutdown = srv.join().unwrap();
    assert!(up_shutdown.drained && up_shutdown.error.is_none());
    assert_eq!(
        down_steps.lock().unwrap()[0]
            .uploads
            .iter()
            .find(|u| u.0 == "pipeline_in_prefill_b1_t64")
            .unwrap()
            .2,
        expected
    );

    // Part 2 (HFI-04 / HFI-11): Dropping StageClient while an external holder (like PeerStore)
    // still holds `Rc<RefCell<StageChannel>>` keeps RDMA slabs alive until channel drops; and
    // if dereg_mr fails at teardown, close() reports drained=false and retains slabs.
    let fabric_hfi04 = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
    let l_hfi04 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a_hfi04 = l_hfi04.local_addr().unwrap();
    let (up2, down2) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let summary_up2 = StageSummary::from_manifest(&up2, StageRole::Upstream, &up_meta).unwrap();
    let f_hfi04_srv = Arc::clone(&fabric_hfi04);
    let stop_hfi04 = Arc::new(AtomicBool::new(false));
    let stop_hfi04_srv = Arc::clone(&stop_hfi04);
    let rdma_srv2 = rdma_on.clone();
    let srv2 = thread::spawn(move || {
        let backend = MockBackend::new("A", up2, Default::default(), Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            l_hfi04,
            Vec::new(),
            &rdma_srv2,
            &test_secret(),
            &summary_up2,
            &stop_hfi04_srv,
            f_hfi04_srv,
        )
    });
    let down_b2 = MockBackend::new("B", down2, Default::default(), Default::default(), Default::default());
    let mut client2 = StageClient::connect_with_rdma(
        down_b2,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a_hfi04,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on,
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
        fabric_hfi04.clone(),
    )
    .unwrap();
    let retained_channel = client2.channel_clone();
    let slab0_weak = client2.boundary_slab_weak(0).unwrap();
    fabric_hfi04.set_fail_dereg_mr(true);
    let shutdown2 = client2.close();
    assert!(!shutdown2.drained, "dereg_mr failure must mark close undrained (HFI-11)");
    drop(client2);
    assert!(
        slab0_weak.upgrade().is_some(),
        "unconfirmed dereg_mr + retained channel must keep MappedSlab mapped (HFI-04/11)"
    );
    drop(retained_channel);
    assert!(
        slab0_weak.upgrade().is_some(),
        "unconfirmed dereg_mr keeps MappedSlab leaked even after channel drops"
    );
    stop_hfi04.store(true, Ordering::Relaxed);
    let _ = srv2.join().unwrap();
}

#[cfg(feature = "roce")]
#[test]
fn asymmetric_rdma_disabled_upstream_completes_single_and_striped_tcp_boundary() {
    use super::rdma::testing::MockStageRdmaFabric;

    for extra_rail in [false, true] {
        let prefill_elems = 256 * 1024;
        let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
        let up_meta = test_metadata("up-core", None);
        let down_meta = test_metadata("down-core", None);
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let (extra_listeners, extra_addrs) = if extra_rail {
            let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
            let a1 = l1.local_addr().unwrap();
            (vec![l1], vec![a1])
        } else {
            (Vec::new(), Vec::new())
        };

        let payload: Vec<u8> = (0..(prefill_elems * 2))
            .map(|i| ((i.wrapping_mul(17) ^ 0x3a) & 0xff) as u8)
            .collect();
        let expected = payload.clone();
        let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
        let mut r1 = empty_records();
        r1[0] = active_record(1, Fence(1), 0, -1);
        up_outcomes.lock().unwrap().push_back(MockOutcome {
            records: r1,
            outputs: vec![BufferReadback {
                buffer_name: "pipeline_out_prefill_b1_t64".into(),
                dtype: Dtype::Bfloat16,
                shape: vec![1, prefill_elems],
                bytes: payload,
            }],
        });

        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let summary_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
        let srv = thread::spawn(move || {
            let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default());
            // Upstream uses `--stage-rdma off` (`rdma_fabric = None`), while B offers RDMA (R03).
            let rdma_off = StageRdmaConfig {
                mode: StageRdmaMode::Off,
                ..Default::default()
            };
            serve_upstream_on_listeners(
                backend,
                l0,
                extra_listeners,
                &rdma_off,
                &test_secret(),
                &summary_up,
                &stop_srv,
            )
        });

        let fabric_down = Arc::new(MockStageRdmaFabric::dual_rail_rocev2());
        let down_steps = Arc::new(Mutex::new(Vec::new()));
        let down_backend = MockBackend::new(
            "B",
            down,
            Default::default(),
            Arc::clone(&down_steps),
            Default::default(),
        );
        let mut client = StageClient::connect_with_rdma(
            down_backend,
            &StageDownstreamConfig {
                decode_batch: None,
                prefill_slice: None,
                migration_pages: None,
                split_from: None,
                connect_addr: a0,
                extra_connect_addrs: extra_addrs,
                rdma: StageRdmaConfig {
                    mode: StageRdmaMode::On,
                    ..Default::default()
                },
                p2p: StageP2pConfig::default(),
                secret: test_secret(),
                metadata: down_meta,
            },
            fabric_down.clone(),
        )
        .unwrap();
        assert_eq!(fabric_down.active_handles(), (0, 0, 0));

        let f1 = client
            .submit_step(
                G_PREFILL,
                &[Upload {
                    buffer: "tokens",
                    offset: 0,
                    bytes: &[3u8; 16],
                }],
                false,
                false,
            )
            .unwrap()
            .unwrap();
        if extra_rail {
            let (_tx, rx) = client.tcp_rail_transfer_counts().unwrap();
            assert_eq!(rx, vec![256 * 1024, 256 * 1024]);
        }
        assert_eq!(client.poll().unwrap().unwrap().fence, f1);
        let down_sd = client.close();
        let up_sd = srv.join().unwrap();
        assert!(down_sd.drained && down_sd.error.is_none());
        assert!(up_sd.drained && up_sd.error.is_none());
        assert_eq!(
            down_steps.lock().unwrap()[0]
                .uploads
                .iter()
                .find(|u| u.0 == "pipeline_in_prefill_b1_t64")
                .unwrap()
                .2,
            expected
        );
    }
}

#[cfg(feature = "roce")]
#[test]
fn upstream_rdma_drain_failure_marks_shutdown_undrained_across_fallback_and_init_rollback() {
    use super::rdma::testing::MockStageRdmaFabric;

    let prefill_elems = 256 * 1024;
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let rdma_on = StageRdmaConfig {
        mode: StageRdmaMode::On,
        ..Default::default()
    };

    // Case A: B declines RDMA after rail-1 `connect_qp` failure while A fails `dereg_mr` during
    // `drain_and_clear_rdma_tx`: upstream `Shutdown` MUST report `drained == false` (R04).
    let (f_up_a, f_dn_a) = MockStageRdmaFabric::dual_rail_rocev2_pair();
    f_dn_a.fail_connect_qp_on_dev("mlx5_1");
    f_up_a.set_fail_dereg_mr(true);
    let la = TcpListener::bind("127.0.0.1:0").unwrap();
    let aa = la.local_addr().unwrap();
    let stop_a = Arc::new(AtomicBool::new(false));
    let stop_a_srv = Arc::clone(&stop_a);
    let sum_a = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let rdma_srv_a = rdma_on.clone();
    let srv_a = thread::spawn(move || {
        let backend = MockBackend::new("A", up.clone(), Default::default(), Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            la,
            Vec::new(),
            &rdma_srv_a,
            &test_secret(),
            &sum_a,
            &stop_a_srv,
            f_up_a,
        )
    });
    let down_b_a = MockBackend::new("B", down.clone(), Default::default(), Default::default(), Default::default());
    let connect_res_a = StageClient::connect_with_rdma(
        down_b_a,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: aa,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on.clone(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta.clone(),
        },
        f_dn_a,
    );
    // Downstream sent DATA_SETUP_CONFIRM(false) and returned Ok, or closes cleanly while upstream
    // fails drain_and_clear_rdma_tx and exits with `drained == false`.
    drop(connect_res_a);
    let up_sd_a = srv_a.join().unwrap();
    assert!(!up_sd_a.drained, "fallback drain failure must set drained=false (R04)");
    assert!(up_sd_a.error.is_some());

    // Case B: Setup-phase rollback failure on upstream BEFORE `channel.set_rdma_tx` (`init_qp` fails
    // on rail 1 AND `destroy_qp` fails during rollback) MUST ALSO set `drained == false` (R04/R05).
    let (up_b, down_b) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let (f_up_b, f_dn_b) = MockStageRdmaFabric::dual_rail_rocev2_pair();
    f_up_b.fail_init_qp_after(1);
    f_up_b.fail_destroy_qp_on_call(0);
    let lb = TcpListener::bind("127.0.0.1:0").unwrap();
    let ab = lb.local_addr().unwrap();
    let stop_b = Arc::new(AtomicBool::new(false));
    let stop_b_srv = Arc::clone(&stop_b);
    let sum_b = StageSummary::from_manifest(&up_b, StageRole::Upstream, &up_meta).unwrap();
    let rdma_srv_b = rdma_on.clone();
    let srv_b = thread::spawn(move || {
        let backend = MockBackend::new("A", up_b, Default::default(), Default::default(), Default::default());
        serve_upstream_with_rdma(
            backend,
            lb,
            Vec::new(),
            &rdma_srv_b,
            &test_secret(),
            &sum_b,
            &stop_b_srv,
            f_up_b,
        )
    });
    let down_back_b = MockBackend::new("B", down_b, Default::default(), Default::default(), Default::default());
    let err_b = StageClient::connect_with_rdma(
        down_back_b,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: ab,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on,
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
        f_dn_b,
    )
    .err()
    .expect("setup rollback failure must abort connect");
    let _ = err_b;
    let up_sd_b = srv_b.join().unwrap();
    assert!(!up_sd_b.drained, "setup-phase rollback failure must set drained=false (R04/R05)");
    assert!(up_sd_b.error.is_some());
}

#[test]
fn disabled_rdma_reply_helper_produces_authenticated_response() {
    let key = [0x91u8; 32];
    let c_chal = [0x92u8; 32];
    let s_chal = [0x93u8; 32];
    let reply = super::transport::encode_rdma_reply_disabled(
        &key,
        &c_chal,
        &s_chal,
        b"fake-nonempty-offer",
        "upstream RDMA disabled",
    );
    // 1-byte flag (0) + 1-byte len + 21-byte reason + 32-byte HMAC-BLAKE2b MAC.
    assert_eq!(reply[0], 0);
    assert!(reply.len() > 32);
}

#[test]
fn upstream_borrowed_output_path_transfers_exact_bytes_over_striped_tcp_without_copy() {
    let prefill_elems = 256 * 1024;
    let boundary_bytes = prefill_elems * 2;
    let offset = 4096usize;
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let expected: Vec<u8> = (0..boundary_bytes)
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 7)) & 0xff) as u8)
        .collect();

    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut records = empty_records();
    records[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: expected.clone(),
        }],
    });

    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let a1 = l1.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let sum_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let srv = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default())
            .with_borrowed_slab(offset + boundary_bytes, offset, false);
        serve_upstream_on_listeners(
            backend,
            l0,
            vec![l1],
            &StageRdmaConfig::default(),
            &test_secret(),
            &sum_up,
            &stop_srv,
        )
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let down_backend = MockBackend::new(
        "B",
        down,
        Default::default(),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a0,
            extra_connect_addrs: vec![a1],
            rdma: StageRdmaConfig::default(),
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
    )
    .unwrap();

    let f1 = client
        .submit_step(
            G_PREFILL,
            &[Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &[9u8; 16],
            }],
            false,
            false,
        )
        .unwrap()
        .unwrap();
    let (_tx, rx) = client.tcp_rail_transfer_counts().unwrap();
    assert_eq!(rx, vec![256 * 1024, 256 * 1024]);
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);
    assert!(client.close().error.is_none());
    assert!(srv.join().unwrap().error.is_none());
    assert_eq!(
        down_steps.lock().unwrap()[0]
            .uploads
            .iter()
            .find(|u| u.0 == "pipeline_in_prefill_b1_t64")
            .unwrap()
            .2,
        expected
    );
}

#[cfg(feature = "roce")]
#[test]
fn upstream_borrowed_output_path_transfers_exact_bytes_over_rdma_inplace() {
    use super::rdma::testing::MockStageRdmaFabric;

    let prefill_elems = 256 * 1024;
    let boundary_bytes = prefill_elems * 2;
    let offset = 4096usize;
    let (up, down) = pipeline_manifests(prefill_elems, 64, 1024, None);
    let up_meta = test_metadata("up-core", None);
    let down_meta = test_metadata("down-core", None);
    let expected: Vec<u8> = (0..boundary_bytes)
        .map(|i| ((i.wrapping_mul(41) ^ (i >> 6)) & 0xff) as u8)
        .collect();

    let (f_up, f_dn) = MockStageRdmaFabric::dual_rail_rocev2_pair();
    let up_outcomes = Arc::new(Mutex::new(VecDeque::new()));
    let mut records = empty_records();
    records[0] = active_record(1, Fence(1), 0, -1);
    up_outcomes.lock().unwrap().push_back(MockOutcome {
        records,
        outputs: vec![BufferReadback {
            buffer_name: "pipeline_out_prefill_b1_t64".into(),
            dtype: Dtype::Bfloat16,
            shape: vec![1, prefill_elems],
            bytes: expected.clone(),
        }],
    });

    let rdma_on = StageRdmaConfig {
        mode: StageRdmaMode::On,
        ..Default::default()
    };
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    let sum_up = StageSummary::from_manifest(&up, StageRole::Upstream, &up_meta).unwrap();
    let f_up_srv = f_up.clone();
    let rdma_srv = rdma_on.clone();
    let srv = thread::spawn(move || {
        let backend = MockBackend::new("A", up, up_outcomes, Default::default(), Default::default())
            .with_borrowed_slab(offset + boundary_bytes, offset, true);
        serve_upstream_with_rdma(
            backend,
            l0,
            Vec::new(),
            &rdma_srv,
            &test_secret(),
            &sum_up,
            &stop_srv,
            f_up_srv,
        )
    });

    let down_steps = Arc::new(Mutex::new(Vec::new()));
    let down_backend = MockBackend::new(
        "B",
        down,
        Default::default(),
        Arc::clone(&down_steps),
        Default::default(),
    );
    let mut client = StageClient::connect_with_rdma(
        down_backend,
        &StageDownstreamConfig {
            decode_batch: None,
            prefill_slice: None,
            migration_pages: None,
            split_from: None,
            connect_addr: a0,
            extra_connect_addrs: Vec::new(),
            rdma: rdma_on,
            p2p: StageP2pConfig::default(),
            secret: test_secret(),
            metadata: down_meta,
        },
        f_dn.clone(),
    )
    .unwrap();

    let f1 = client
        .submit_step(
            G_PREFILL,
            &[Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &[11u8; 16],
            }],
            false,
            false,
        )
        .unwrap()
        .unwrap();
    assert!(
        f_up.rdma_write_imm_count() > 0,
        "external slab zero-copy RDMA TX must post RDMA writes directly"
    );
    assert_eq!(client.poll().unwrap().unwrap().fence, f1);
    let down_sd = client.close();
    let up_sd = srv.join().unwrap();
    assert!(down_sd.drained && down_sd.error.is_none());
    assert!(up_sd.drained && up_sd.error.is_none());
    assert_eq!(
        down_steps.lock().unwrap()[0]
            .uploads
            .iter()
            .find(|u| u.0 == "pipeline_in_prefill_b1_t64")
            .unwrap()
            .2,
        expected
    );
}
