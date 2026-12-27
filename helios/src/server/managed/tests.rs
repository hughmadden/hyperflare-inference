/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    execution::{
        CompletionRecord, ExecutionManifest, FrameCompletion, GraphKind, SleepController,
        SleepLevel, SleepOutcome, SleepStatus, Upload, WakeOutcome,
    },
    model::{
        CoreCapabilities, Modality, ModelConfig,
        contract::{
            CoreParameter, CoreParameterRange, GraphOperation, InputIndexing, ValueSource,
        },
    },
    scheduler::{DiffusionPolicyConfig, PolicyConfig, SchedulerLimits},
    server::{
        Bootstrap, HttpState, ModelRuntime, QosVerifierConfig, ServerConfig, ServingRuntime,
        models::{ModelAliases, parse_model_alias, validate_and_resolve_aliases},
        router,
        runtime::RuntimeExecutor,
    },
};
use axum::http::StatusCode;
use base64::{
    Engine as _,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use ring::{
    digest::{SHA256, digest},
    rand::{SecureRandom, SystemRandom},
    signature::{Ed25519KeyPair, KeyPair},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    net::SocketAddr,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    sync::{Semaphore, watch},
};

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let mut seed = [0u8; 8];
        SystemRandom::new()
            .fill(&mut seed)
            .expect("OS randomness available");
        let dir = std::env::temp_dir().join(format!(
            "flare-qos-http-{prefix}-{:016x}",
            u64::from_le_bytes(seed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn asset(&self, name: &str, bytes: &[u8]) -> Value {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        json!({
            "path": path.to_string_lossy(),
            "sha256": hex_lower(digest(&SHA256, bytes).as_ref()),
        })
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

struct TestSigner {
    keypair: Ed25519KeyPair,
    nonce_counter: AtomicUsize,
}

impl TestSigner {
    fn new() -> Self {
        let rng = SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let keypair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        Self {
            keypair,
            nonce_counter: AtomicUsize::new(1),
        }
    }

    fn verifier_config(&self, targets: &[(&str, &str)], vip_slots: usize) -> QosVerifierConfig {
        let mut map = BTreeMap::new();
        for &(alias, canonical) in targets {
            map.insert(alias.to_owned(), canonical.to_owned());
        }
        let raw = json!({
            "v": 1,
            "public_key": URL_SAFE_NO_PAD.encode(self.keypair.public_key().as_ref()),
            "targets": map,
            "vip_slots": vip_slots,
        })
        .to_string();
        let pin = hex_lower(digest(&SHA256, raw.as_bytes()).as_ref());
        QosVerifierConfig::from_bytes(raw.as_bytes(), &pin).unwrap()
    }

    fn next_nonce(&self) -> String {
        let nonce_id = self.nonce_counter.fetch_add(1, Ordering::Relaxed) as u128;
        format!("{nonce_id:032x}")
    }

    fn base_claims(
        &self,
        audience: &str,
        target: &str,
        canonical_model: &str,
        lane: &str,
    ) -> Value {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        json!({
            "v": 1,
            "aud": audience,
            "nonce": self.next_nonce(),
            "iat": now.saturating_sub(1),
            "exp": now + 30,
            "subject": "a".repeat(32),
            "model": canonical_model,
            "target": target,
            "revision": 1,
            "lane": lane,
            "batch_wait_s": 0,
            "max_concurrent": 4,
            "rolling_5h": null,
            "monthly": null,
        })
    }

    fn sign(
        &self,
        audience: &str,
        body: &[u8],
        target: &str,
        canonical_model: &str,
        lane: &str,
    ) -> String {
        let claims = self.base_claims(audience, target, canonical_model, lane);
        self.sign_claims(body, &claims)
    }

    fn sign_with_nonce(
        &self,
        audience: &str,
        body: &[u8],
        target: &str,
        canonical_model: &str,
        lane: &str,
        nonce: &str,
    ) -> String {
        let mut claims = self.base_claims(audience, target, canonical_model, lane);
        claims["nonce"] = json!(nonce);
        self.sign_claims(body, &claims)
    }

    fn sign_for_subject(
        &self,
        audience: &str,
        body: &[u8],
        target: &str,
        canonical_model: &str,
        lane: &str,
        subject_hex: &str,
    ) -> String {
        let mut claims = self.base_claims(audience, target, canonical_model, lane);
        claims["subject"] = json!(subject_hex);
        self.sign_claims(body, &claims)
    }

    fn sign_claims(&self, body: &[u8], claims: &Value) -> String {
        let payload_b64 = URL_SAFE_NO_PAD.encode(claims.to_string().as_bytes());
        let body_hex = hex_lower(digest(&SHA256, body).as_ref());
        let message = format!(
            "inference-qos-v1\nPOST\n/v1/chat/completions\n{body_hex}\n{payload_b64}"
        );
        let sig = self.keypair.sign(message.as_bytes());
        format!("{payload_b64}.{}", URL_SAFE_NO_PAD.encode(sig.as_ref()))
    }
}

#[derive(Clone, Copy)]
struct MockSlot {
    consumed: i64,
    generated: i64,
    max_new_tokens: i64,
    finished: bool,
}

const STEERING_BUFFER: &str = "request_steering_scale";

#[derive(Clone, Debug)]
struct RecordedStep {
    kind: GraphKind,
    steering_scales: Vec<f32>,
}

struct MockTextExecutor {
    manifest: ExecutionManifest,
    next_fence: u64,
    slots: Vec<Option<MockSlot>>,
    in_flight: VecDeque<(crate::cache::Fence, usize, Vec<CompletionRecord>, bool)>,
    recorded: Arc<Mutex<Vec<RecordedStep>>>,
    decode_gate: Arc<AtomicBool>,
}

impl MockTextExecutor {
    fn new(
        manifest: ExecutionManifest,
        recorded: Arc<Mutex<Vec<RecordedStep>>>,
        decode_gate: Arc<AtomicBool>,
    ) -> Self {
        let slot_count = manifest.request_capacity();
        Self {
            manifest,
            next_fence: 1,
            slots: vec![None; slot_count],
            in_flight: VecDeque::new(),
            recorded,
            decode_gate,
        }
    }
}

impl RuntimeExecutor for MockTextExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    fn can_submit_step(
        &self,
        _graph: usize,
        requires_empty_queue: bool,
        _blocks_following: bool,
    ) -> bool {
        if requires_empty_queue && !self.in_flight.is_empty() {
            return false;
        }
        if self.in_flight.back().is_some_and(|(_, _, _, blocks)| *blocks) {
            return false;
        }
        self.in_flight.len() < 2
    }

    fn next_fence(&self) -> Result<crate::cache::Fence> {
        Ok(crate::cache::Fence(self.next_fence))
    }

    fn submit_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<crate::cache::Fence>> {
        if !self.can_submit_step(graph, requires_empty_queue, blocks_following) {
            return Ok(None);
        }
        let kind = self.manifest.graphs[graph].kind;
        let fence = crate::cache::Fence(self.next_fence);
        self.next_fence += 1;
        let mut upload_map: HashMap<String, Vec<u8>> = HashMap::new();
        for u in uploads {
            let buf = self.manifest.buffer(u.buffer)?;
            let entry = upload_map
                .entry(u.buffer.to_owned())
                .or_insert_with(|| vec![0u8; buf.nbytes]);
            entry[u.offset..u.offset + u.bytes.len()].copy_from_slice(u.bytes);
        }
        let (live_rows, slot_bytes, gen_bytes) = if matches!(kind, GraphKind::Init | GraphKind::Restore)
        {
            (
                i32::from_le_bytes(upload_map["admission_count"][0..4].try_into().unwrap()) as usize,
                upload_map["admission_slots"].as_slice(),
                upload_map["admission_generations"].as_slice(),
            )
        } else {
            (
                i32::from_le_bytes(upload_map["live_rows"][0..4].try_into().unwrap()) as usize,
                upload_map["row_slot_ids"].as_slice(),
                upload_map["row_generations"].as_slice(),
            )
        };
        let mut records = vec![CompletionRecord::default(); self.slots.len()];
        let mut steering_scales = Vec::new();
        for r in 0..live_rows {
            let slot = i32::from_le_bytes(slot_bytes[r * 4..r * 4 + 4].try_into().unwrap()) as usize;
            let generation =
                i64::from_le_bytes(gen_bytes[r * 8..r * 8 + 8].try_into().unwrap()) as u64;
            if let Some(scale_bytes) = upload_map.get(STEERING_BUFFER) {
                steering_scales.push(f32::from_le_bytes(
                    scale_bytes[r * 4..r * 4 + 4].try_into().unwrap(),
                ));
            }
            match kind {
                GraphKind::Init | GraphKind::Restore => {
                    let consumed = i64::from_le_bytes(
                        upload_map["state_expected_consumed"][r * 8..r * 8 + 8]
                            .try_into()
                            .unwrap(),
                    );
                    let max_new = i64::from_le_bytes(
                        upload_map["admission_max_new_tokens"][r * 8..r * 8 + 8]
                            .try_into()
                            .unwrap(),
                    );
                    self.slots[slot] = Some(MockSlot {
                        consumed,
                        generated: 0,
                        max_new_tokens: max_new,
                        finished: false,
                    });
                    records[slot] = CompletionRecord {
                        status: 1,
                        generation: generation as i64,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: consumed,
                        generated_tokens: 0,
                        token_id: -1,
                        ..Default::default()
                    };
                }
                GraphKind::Snapshot => {
                    let st = self.slots[slot].unwrap();
                    records[slot] = CompletionRecord {
                        status: 1,
                        generation: generation as i64,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: st.consumed,
                        generated_tokens: st.generated,
                        token_id: -1,
                        ..Default::default()
                    };
                    if st.generated >= st.max_new_tokens {
                        self.slots[slot] = None;
                    }
                }
                GraphKind::Prefill => {
                    let qlen = i32::from_le_bytes(
                        upload_map["query_lengths"][r * 4..r * 4 + 4]
                            .try_into()
                            .unwrap(),
                    ) as i64;
                    let sample = i32::from_le_bytes(
                        upload_map["sample_enabled"][r * 4..r * 4 + 4]
                            .try_into()
                            .unwrap(),
                    ) != 0;
                    let st = self.slots[slot].as_mut().unwrap();
                    st.consumed += qlen;
                    let token_id = if sample {
                        st.generated += 1;
                        b'O' as i64
                    } else {
                        -1
                    };
                    let finished = sample && st.generated >= st.max_new_tokens;
                    if finished {
                        st.finished = true;
                    }
                    records[slot] = CompletionRecord {
                        status: if finished { 2 } else { 1 },
                        generation: generation as i64,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: st.consumed,
                        generated_tokens: st.generated,
                        token_id,
                        ..Default::default()
                    };
                }
                GraphKind::Resume | GraphKind::Decode => {
                    let st = self.slots[slot].as_mut().unwrap();
                    if kind == GraphKind::Decode {
                        st.consumed += 1;
                    }
                    st.generated += 1;
                    let token_id = if st.generated == 1 {
                        b'O' as i64
                    } else {
                        b'K' as i64
                    };
                    let finished = st.generated >= st.max_new_tokens;
                    if finished {
                        st.finished = true;
                    }
                    records[slot] = CompletionRecord {
                        status: if finished { 2 } else { 1 },
                        generation: generation as i64,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: st.consumed,
                        generated_tokens: st.generated,
                        token_id,
                        ..Default::default()
                    };
                }
                other => panic!("unexpected mock graph kind {other:?}"),
            }
        }
        self.recorded.lock().unwrap().push(RecordedStep {
            kind,
            steering_scales,
        });
        self.in_flight
            .push_back((fence, graph, records, blocks_following));
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some((_, graph_index, _, _)) = self.in_flight.front() {
            let kind = self.manifest.graphs[*graph_index].kind;
            if matches!(kind, GraphKind::Decode | GraphKind::Resume)
                && !self.decode_gate.load(Ordering::Acquire)
            {
                return Ok(None);
            }
        }
        let Some((fence, graph_index, records, _)) = self.in_flight.pop_front() else {
            return Ok(None);
        };
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(1_000_000);
        Ok(Some(FrameCompletion {
            fence,
            graph_index,
            records: records.into(),
            logprobs: None,
            prompt_logprobs: None,
            speculative_survival: None,
            proposal_confidence: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            timing: crate::execution::ExecutionTiming {
                gpu_ns,
                wall_ns: 1_000_000,
                queued: false,
                readiness: None,
                grammar_wait_ns: None,
            },
        }))
    }

    fn park(&self) -> bool {
        self.in_flight.is_empty()
    }

    fn outstanding(&self) -> usize {
        self.in_flight.len()
    }

    fn has_copy_gate(&self) -> bool {
        false
    }

    fn set_offload_background_urgent(&self, _urgent: bool) {}

    fn close(&mut self) -> crate::Shutdown {
        crate::Shutdown {
            drained: true,
            error: None,
        }
    }
}

struct CountingSleepController {
    sleeping: AtomicBool,
    wake_calls: AtomicUsize,
}

impl CountingSleepController {
    fn new() -> Self {
        Self {
            sleeping: AtomicBool::new(false),
            wake_calls: AtomicUsize::new(0),
        }
    }

    fn wake_calls(&self) -> usize {
        self.wake_calls.load(Ordering::Acquire)
    }
}

impl SleepController for CountingSleepController {
    fn validate(&self, _level: SleepLevel) -> Result<()> {
        Ok(())
    }

    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
        self.sleeping.store(true, Ordering::Release);
        Ok(SleepOutcome {
            level: level.as_u8(),
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
        })
    }

    fn wake(&self) -> Result<WakeOutcome> {
        self.wake_calls.fetch_add(1, Ordering::AcqRel);
        self.sleeping.store(false, Ordering::Release);
        Ok(WakeOutcome { restored_bytes: 0 })
    }

    fn status(&self) -> SleepStatus {
        let sleeping = self.sleeping.load(Ordering::Acquire);
        SleepStatus {
            is_sleeping: sleeping,
            level: sleeping.then_some(1),
            reclaimed_bytes: 0,
            kept_mapped_bytes: 0,
            host_backup_bytes: 0,
        }
    }

    fn default_sleep_level(&self) -> SleepLevel {
        SleepLevel::Level1
    }
}

struct FixtureOptions {
    aliases: bool,
    api_key: Option<String>,
    managed: Option<ManagedQos>,
    max_body_bytes: usize,
    wake_on_request: bool,
    sleep_controller: Option<Arc<CountingSleepController>>,
}

struct LiveHttpFixture {
    _dir: TempDir,
    addr: SocketAddr,
    state: Arc<HttpState>,
    runtime: Arc<ModelRuntime>,
    recorded: Arc<Mutex<Vec<RecordedStep>>>,
    decode_gate: Arc<AtomicBool>,
    serving: tokio::task::JoinHandle<()>,
}

impl Drop for LiveHttpFixture {
    fn drop(&mut self) {
        self.serving.abort();
        let _ = self.runtime.close();
    }
}

fn enable_steering_core_parameter(config: &mut ModelConfig) {
    config.contract.core_parameters = vec![CoreParameter {
        name: "steering_scale".into(),
        default_value: 0.0,
        range: Some(CoreParameterRange { min: 0.0, max: 2.0 }),
    }];
    for graph in &mut config.contract.graphs {
        if !matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Resume
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
        ) {
            continue;
        }
        let mut binding = crate::model::testing::binding(
            STEERING_BUFFER,
            ValueSource::CoreParameter,
            InputIndexing::RequestRow,
            0,
            0,
        );
        binding.parameter = "steering_scale".into();
        graph.inputs.push(binding);
    }
}

fn build_test_aliases(
    model: &ModelConfig,
    capabilities: Arc<CoreCapabilities>,
    served_names: &[String],
) -> ModelAliases {
    let raw = vec![
        parse_model_alias("deepseek-v4.1-flash=steering_scale=0.0").unwrap(),
        parse_model_alias("DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0").unwrap(),
    ];
    let resolved = validate_and_resolve_aliases(&model.contract, &raw).unwrap();
    ModelAliases::new(
        model.clone(),
        capabilities,
        served_names.to_vec(),
        resolved,
        None,
    )
}

fn build_bootstrap_pair(aliases: bool) -> (TempDir, Bootstrap, ExecutionManifest) {
    let dir = TempDir::new("bootstrap");
    let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
        .map(|b| {
            let ch = match b {
                33..=126 => char::from_u32(b).unwrap(),
                0..=32 => char::from_u32(256 + b).unwrap(),
                _ => char::from_u32(256 + 33).unwrap(),
            };
            (ch.to_string(), b)
        })
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens([
            tokenizers::AddedToken::from("<|assistant|>", true),
            tokenizers::AddedToken::from("<|eos|>", true),
        ])
        .unwrap();
    let eos_id = tokenizer.token_to_id("<|eos|>").unwrap();
    let tokenizer_asset = dir.asset(
        "tokenizer.json",
        tokenizer.to_string(false).unwrap().as_bytes(),
    );
    let template_asset = dir.asset(
        "chat_template.jinja",
        b"{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for part in m.content %}{% if part.type in ['image', 'image_url'] %}img{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}{% mark %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
    );
    let mut model =
        crate::frontend::test_support::model_config(crate::model::testing::metadata());
    model.model_id = "org/ds41".into();
    model.prepared_sequence_tokens = 2048;
    model.limits = SchedulerLimits {
        request_slots: 4,
        max_active: 4,
        max_sequence_tokens: 2048,
        prefill_chunk_size: 512,
        pages: 64,
        snapshots: 40,
    };
    model.eos_token_ids = vec![eos_id];
    model.sampling_defaults.top_k = -1;
    model.contract.frontend.position_dimensions = 0;
    model.contract.frontend.assistant_marker = "<|assistant|>".into();
    model.contract.vocabulary = tokenizer.get_vocab_size(true);
    model.contract.input_vocabulary = model.contract.vocabulary;
    model.contract.graphs.retain(|graph| graph.kind != GraphOperation::Speculative);
    for graph in &mut model.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                ValueSource::ImageFeatureIndex
                    | ValueSource::ImageFeatureSlot
                    | ValueSource::PromptPosition
            )
        });
    }
    if aliases {
        enable_steering_core_parameter(&mut model);
    }
    let mut manifest = crate::model::testing::manifest(&model);
    for (index, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    crate::model::catalog::validate(&model, &manifest).unwrap();
    let config = json!({
        "identity": "11".repeat(32),
        "model_id": "org/ds41",
        "served_names": ["deepseek-v4.1-flash"],
        "max_sequence_tokens": model.prepared_sequence_tokens,
        "prefill_chunk_size": model.limits.prefill_chunk_size,
        "pages": model.limits.pages,
        "snapshots": model.limits.snapshots,
        "model_contract": model.contract,
        "sampling_defaults": model.sampling_defaults,
        "frontend": {"tokenizer": {}, "eos_token_ids": [eos_id]},
        "assets": {"tokenizer": tokenizer_asset, "chat_template": template_asset},
    });
    let bootstrap = Bootstrap::load(&config.to_string(), &manifest).unwrap();
    (dir, bootstrap, manifest)
}

async fn spawn_fixture(opts: FixtureOptions) -> LiveHttpFixture {
    spawn_fixture_with_extras(opts, None, None).await
}

async fn spawn_fixture_with_extras(
    opts: FixtureOptions,
    images: Option<Arc<crate::frontend::images::ImageProcessor>>,
    thinking_token_budget: Option<u32>,
) -> LiveHttpFixture {
    let (dir, bootstrap, manifest) = build_bootstrap_pair(opts.aliases);
    let frontend = Arc::new(bootstrap.frontend);
    let capabilities = Arc::new(
        CoreCapabilities::from_contract(&bootstrap.model.contract, &manifest).unwrap(),
    );
    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            bootstrap.model.contract.vocabulary,
            &bootstrap.model.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let decode_gate = Arc::new(AtomicBool::new(true));
    let recorded_exec = recorded.clone();
    let gate_exec = decode_gate.clone();
    let runtime = Arc::new(
        ModelRuntime::start_with_executor(
            manifest,
            bootstrap.model,
            16,
            64,
            frontend.clone(),
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| Ok(MockTextExecutor::new(exec_manifest, recorded_exec, gate_exec)),
        )
        .unwrap(),
    );
    let mut sleep_paused = false;
    if let Some(controller) = opts.sleep_controller {
        runtime.attach_sleep_controller(controller);
        runtime.sleep(SleepLevel::Level1, Duration::from_secs(2)).unwrap();
        sleep_paused = true;
    }
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let aliases = Arc::new(std::sync::RwLock::new(if opts.aliases {
        build_test_aliases(runtime.config(), capabilities.clone(), &served_names)
    } else {
        ModelAliases::new(
            runtime.config().clone(),
            capabilities.clone(),
            served_names.clone(),
            Vec::new(),
            thinking_token_budget,
        )
    }));
    let response_model = {
        let guard = aliases.read().unwrap();
        guard
            .aliases()
            .first()
            .map(|alias| alias.name.clone())
            .unwrap_or_else(|| {
                crate::server::models::response_name(runtime.config(), &served_names).to_owned()
            })
    };
    let state = Arc::new(HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: runtime.clone(),
            grammar: Some(grammar),
        },
        capabilities,
        frontend,
        images,
        frontend_slots: Arc::new(Semaphore::new(2)),
        ingress_slots: Arc::new(Semaphore::new(8)),
        websockets: Arc::default(),
        control_slots: Arc::new(Semaphore::new(16)),
        telemetry_slots: Arc::new(Semaphore::new(16)),
        max_body_bytes: opts.max_body_bytes,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: opts.api_key,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: false,
        owner_header: None,
        enable_grpc_continuations: false,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: served_names.clone(),
        thinking_token_budget,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        aliases,
        overlays: crate::server::overlays::OverlayManager::empty(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(!sleep_paused),
        sleep_paused_admission: AtomicBool::new(sleep_paused),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: opts.wake_on_request,
        last_activity_ms: Default::default(),
        shutdown_tx: watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        qos: opts.managed,
    });
    let app = router(state.clone(), &served_names, opts.max_body_bytes)
        .layer(axum::Extension(crate::server::AdminListenerEnabled(false)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    LiveHttpFixture {
        _dir: dir,
        addr,
        state,
        runtime,
        recorded,
        decode_gate,
        serving,
    }
}

fn png_data_url(width: u32, height: u32) -> String {
    let mut info = png::Info::with_size(width, height);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Eight;
    let mut bytes = Vec::new();
    {
        let encoder = png::Encoder::with_info(&mut bytes, info).unwrap();
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&vec![255; width as usize * height as usize * 3])
            .unwrap();
    }
    format!("data:image/png;base64,{}", STANDARD.encode(bytes))
}

struct HttpResponse {
    status: u16,
    headers: HashMap<String, Vec<String>>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .and_then(|vals| vals.first())
            .map(String::as_str)
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

fn decode_chunked(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let Some(pos) = raw.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&raw[..pos])
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .trim();
        let size = usize::from_str_radix(size_str, 16).unwrap();
        raw = &raw[pos + 2..];
        if size == 0 {
            break;
        }
        out.extend_from_slice(&raw[..size]);
        raw = &raw[size + 2..];
    }
    out
}

fn parse_http_response(raw: &[u8]) -> HttpResponse {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("valid HTTP response head");
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap();
    let status: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut headers: HashMap<String, Vec<String>> = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers
                .entry(k.trim().to_ascii_lowercase())
                .or_default()
                .push(v.trim().to_owned());
        }
    }
    let body_raw = &raw[split + 4..];
    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|vals| vals.iter().any(|v| v.to_ascii_lowercase().contains("chunked")));
    let body = if is_chunked {
        decode_chunked(body_raw)
    } else {
        body_raw.to_vec()
    };
    HttpResponse {
        status,
        headers,
        body,
    }
}

async fn send_raw_http(addr: SocketAddr, request_bytes: &[u8]) -> HttpResponse {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    stream.write_all(request_bytes).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    parse_http_response(&raw)
}

async fn send_http(
    addr: SocketAddr,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> HttpResponse {
    let mut req = format!("{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n");
    let has_cl = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("content-length"));
    let has_te = headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding"));
    for (k, v) in headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(bytes) = body {
        if !has_cl && !has_te {
            req.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
        }
        req.push_str("\r\n");
        let mut raw = req.into_bytes();
        raw.extend_from_slice(bytes);
        send_raw_http(addr, &raw).await
    } else {
        req.push_str("\r\n");
        send_raw_http(addr, req.as_bytes()).await
    }
}

fn encode_chunked_chunks(chunks: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in chunks {
        out.extend_from_slice(format!("{:x}\r\n", chunk.len()).as_bytes());
        out.extend_from_slice(chunk);
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"0\r\n\r\n");
    out
}

#[test]
fn qos_startup_validation_enforces_loopback_text_only_vip_slots_and_aliases() {
    let (_dir, bootstrap, manifest) = build_bootstrap_pair(true);
    let model = bootstrap.model;
    let capabilities = CoreCapabilities::from_contract(&model.contract, &manifest).unwrap();
    let signer = TestSigner::new();
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let aliases = build_test_aliases(&model, Arc::new(capabilities.clone()), &served_names);
    let empty_aliases = ModelAliases::new(
        model.clone(),
        Arc::new(capabilities.clone()),
        served_names,
        Vec::new(),
        None,
    );
    let verifier = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("DeepSeek-V4.1-Flash-1214-Uncensored", "flash-warmind"),
        ],
        1,
    );
    let mut server_config = ServerConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        served_names: vec!["deepseek-v4.1-flash".into()],
        ..Default::default()
    };

    // Valid IPv4 and IPv6 loopback binds pass with locked model aliases.
    validate_startup(&verifier, &server_config, &model, &capabilities, &aliases).unwrap();
    server_config.bind = "[::1]:0".parse().unwrap();
    validate_startup(&verifier, &server_config, &model, &capabilities, &aliases).unwrap();

    // Non-loopback binds fail closed.
    for non_loopback in ["0.0.0.0:8000", "[::]:8000", "10.0.0.5:8000"] {
        server_config.bind = non_loopback.parse().unwrap();
        let err = validate_startup(&verifier, &server_config, &model, &capabilities, &aliases)
            .unwrap_err()
            .to_string();
        assert!(err.contains("loopback"), "{non_loopback}: {err}");
    }
    server_config.bind = "127.0.0.1:0".parse().unwrap();

    // vip_slots must be strictly less than model.limits.max_active (4).
    let zero_vip = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 0);
    validate_startup(&zero_vip, &server_config, &model, &capabilities, &aliases).unwrap();
    let max_ok_vip = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 3);
    validate_startup(&max_ok_vip, &server_config, &model, &capabilities, &aliases).unwrap();
    for bad_vip in [4, 5] {
        let bad = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], bad_vip);
        let err = validate_startup(&bad, &server_config, &model, &capabilities, &aliases)
            .unwrap_err()
            .to_string();
        assert!(err.contains("vip_slots"), "bad_vip={bad_vip}: {err}");
    }

    // Unknown target aliases fail closed (including bare model_id when aliases are configured).
    let unknown = signer.verifier_config(&[("unlisted-alias", "flash")], 1);
    let err = validate_startup(&unknown, &server_config, &model, &capabilities, &aliases)
        .unwrap_err()
        .to_string();
    assert!(err.contains("unlisted-alias"), "{err}");
    let bare_id = signer.verifier_config(&[("org/ds41", "flash")], 1);
    let err_bare = validate_startup(&bare_id, &server_config, &model, &capabilities, &aliases)
        .unwrap_err()
        .to_string();
    assert!(err_bare.contains("org/ds41"), "{err_bare}");
    let err_no_alias =
        validate_startup(&verifier, &server_config, &model, &capabilities, &empty_aliases)
            .unwrap_err()
            .to_string();
    assert!(
        err_no_alias.contains("DeepSeek-V4.1-Flash-1214-Uncensored"),
        "{err_no_alias}"
    );

    // Vision-input text cores stay supported.
    let mut vl_caps = capabilities.clone();
    vl_caps.input_modalities.push(Modality::Image);
    validate_startup(&verifier, &server_config, &model, &vl_caps, &aliases).unwrap();

    // Diffusion / omni cores fail closed.
    let mut omni_model: ModelConfig = model.clone();
    let mut diff_graph = omni_model.contract.graphs[0].clone();
    diff_graph.kind = GraphOperation::DiffusionDenoise;
    omni_model.contract.graphs.push(diff_graph.clone());
    let err_omni =
        validate_startup(&verifier, &server_config, &omni_model, &capabilities, &aliases)
            .unwrap_err()
            .to_string();
    assert!(err_omni.contains("text-output"), "{err_omni}");

    let mut diff_only_model: ModelConfig = model.clone();
    diff_only_model.contract.graphs = vec![diff_graph];
    let err_diff = validate_startup(
        &verifier,
        &server_config,
        &diff_only_model,
        &capabilities,
        &aliases,
    )
    .unwrap_err()
    .to_string();
    assert!(err_diff.contains("text-output"), "{err_diff}");
}

#[tokio::test]
async fn qos_health_advertises_fresh_audience_and_omits_when_unhealthy_or_unmanaged() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);

    let managed_a = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture_a = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed_a),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;

    let health_a = send_http(fixture_a.addr, "GET", "/health", &[], None).await;
    assert_eq!(health_a.status, 200);
    let aud_a = health_a
        .header(AUDIENCE_HEADER)
        .expect("managed healthy /health must advertise audience")
        .to_owned();
    assert_eq!(aud_a.len(), 32);

    // Restarted listener mints a fresh audience and rejects proofs signed for the previous boot.
    let managed_b = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture_b = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed_b),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let health_b = send_http(fixture_b.addr, "GET", "/health", &[], None).await;
    assert_eq!(health_b.status, 200);
    let aud_b = health_b.header(AUDIENCE_HEADER).unwrap().to_owned();
    assert_ne!(aud_a, aud_b);

    let body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let stale_proof = signer.sign(&aud_a, body, "deepseek-v4.1-flash", "flash", "default");
    let rejected = send_http(
        fixture_b.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &stale_proof)],
        Some(body),
    )
    .await;
    assert_eq!(rejected.status, 403);

    // Unhealthy managed server omits audience header and returns 503.
    let _ = fixture_a.runtime.close();
    let unhealthy = send_http(fixture_a.addr, "GET", "/health", &[], None).await;
    assert_eq!(unhealthy.status, 503);
    assert!(unhealthy.header(AUDIENCE_HEADER).is_none());

    // Unmanaged server never advertises audience.
    let unmanaged = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: None,
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let health_u = send_http(unmanaged.addr, "GET", "/health", &[], None).await;
    assert_eq!(health_u.status, 200);
    assert!(health_u.header(AUDIENCE_HEADER).is_none());
}

#[tokio::test]
async fn qos_managed_router_rejects_unsupported_routes_before_auth_wake_or_ingress() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let sleep = Arc::new(CountingSleepController::new());
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: Some("backend-secret".into()),
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: true,
        sleep_controller: Some(sleep.clone()),
    })
    .await;

    let cases: &[(&str, &str, &[(&str, &str)], Option<&[u8]>)] = &[
        ("POST", "/v1/completions", &[], Some(br#"{"prompt":"hi"}"#)),
        ("POST", "/v1/messages", &[], Some(br#"{"messages":[]}"#)),
        ("POST", "/v1/messages/count_tokens", &[], Some(br#"{"messages":[]}"#)),
        ("POST", "/v1/responses", &[], Some(br#"{"input":"hi"}"#)),
        ("GET", "/v1/responses", &[], None),
        (
            "GET",
            "/v1/responses",
            &[
                ("Connection", "Upgrade"),
                ("Upgrade", "websocket"),
                ("Sec-WebSocket-Version", "13"),
                ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
            ],
            None,
        ),
        ("POST", "/v1/images/generations", &[], Some(br#"{"prompt":"cat"}"#)),
        ("POST", "/v1/images/edits", &[], Some(br#"{}"#)),
        ("POST", "/v1/systemone", &[], Some(br#"{}"#)),
        ("POST", "/v1/decisions", &[], Some(br#"{}"#)),
        ("GET", "/v1/sleep", &[], None),
        ("POST", "/v1/sleep", &[], Some(b"{}")),
        ("POST", "/v1/wake_up", &[], Some(b"{}")),
        ("POST", "/v1/cache/reset", &[], Some(b"{}")),
        ("GET", "/v1/worker", &[], None),
        ("POST", "/api/show", &[], Some(br#"{"model":"deepseek-v4.1-flash"}"#)),
        ("GET", "/api/show", &[], None),
        ("GET", "/api/tags", &[], None),
        ("GET", "/v1/models/deepseek-v4.1-flash", &[], None),
        ("GET", "/v1/models/", &[], None),
        ("GET", "/v1/models?all=1", &[], None),
        ("POST", "/v1/models", &[], Some(b"{}")),
        ("HEAD", "/v1/models", &[], None),
        ("GET", "/v1/model/info", &[], None),
        ("GET", "/model/info", &[], None),
        ("POST", "/v1/chat/completions/", &[], Some(b"{}")),
        ("POST", "/v1/chat/completions?override=1", &[], Some(b"{}")),
        ("POST", "/v1/chat/completions?", &[], Some(b"{}")),
        ("GET", "/v1/chat/completions", &[], None),
        ("HEAD", "/health", &[], None),
        ("GET", "/health?x=1", &[], None),
        ("POST", "/health", &[], Some(b"{}")),
        ("POST", "/metrics", &[], Some(b"{}")),
        ("HEAD", "/metrics", &[], None),
        ("GET", "/v1/streams/", &[], None),
        ("GET", "/v1/streams?foo=1", &[], None),
        ("POST", "/v1/streams/s1/unknown", &[], Some(b"{}")),
        ("GET", "/v1/streams/s1/telemetry?bad=1", &[], None),
    ];

    for &(method, target, extra, body) in cases {
        let resp = send_http(fixture.addr, method, target, extra, body).await;
        assert_eq!(
            resp.status, 404,
            "expected 404 for {method} {target}, got {} ({})",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
    }

    assert_eq!(sleep.wake_calls(), 0, "unsupported routes must not trigger wake");
    assert_eq!(
        fixture.state.ingress_slots.available_permits(),
        fixture.state.ingress_capacity
    );

    // Direct handler calls also fail closed when managed QoS is enabled.
    let permit = Arc::new(
        fixture
            .state
            .ingress_slots
            .clone()
            .try_acquire_owned()
            .unwrap(),
    );
    let direct_req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(axum::body::Body::from("{}"))
        .unwrap();
    let direct_http = crate::server::http::generate(
        axum::extract::State(fixture.state.clone()),
        direct_req,
    )
    .await;
    assert_eq!(direct_http.status(), StatusCode::NOT_FOUND);

    let img_req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/images/generations")
        .body(axum::body::Body::from("{}"))
        .unwrap();
    let direct_img = crate::server::images::generate(
        axum::extract::State(fixture.state.clone()),
        img_req,
    )
    .await;
    assert_eq!(direct_img.status(), StatusCode::NOT_FOUND);
    drop(permit);
}

#[tokio::test]
async fn qos_signed_chat_completions_nonstreaming_streaming_aliases_and_backend_auth() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("DeepSeek-V4.1-Flash-1214-Uncensored", "flash-warmind"),
        ],
        1,
    );
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: Some("backend-secret".into()),
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;

    // Health and metrics stay unauthenticated; /v1/models requires configured backend auth.
    let health = send_http(fixture.addr, "GET", "/health", &[], None).await;
    assert_eq!(health.status, 200);
    let aud = health.header(AUDIENCE_HEADER).unwrap().to_owned();
    let metrics = send_http(fixture.addr, "GET", "/metrics", &[], None).await;
    assert_eq!(metrics.status, 200);
    assert_eq!(
        send_http(fixture.addr, "GET", "/v1/models", &[], None).await.status,
        401
    );
    let models = send_http(
        fixture.addr,
        "GET",
        "/v1/models",
        &[("Authorization", "Bearer backend-secret")],
        None,
    )
    .await;
    assert_eq!(models.status, 200);
    let models_json = models.json();
    let model_ids: Vec<&str> = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|card| card["id"].as_str())
        .collect();
    assert!(model_ids.contains(&"deepseek-v4.1-flash"), "{model_ids:?}");
    assert!(
        model_ids.contains(&"DeepSeek-V4.1-Flash-1214-Uncensored"),
        "{model_ids:?}"
    );
    // Exact /v1/streams control routes require backend auth (401) AND signed Ed25519 QoS proof (403).
    assert_eq!(
        send_http(fixture.addr, "GET", "/v1/streams", &[], None)
            .await
            .status,
        401
    );
    assert_eq!(
        send_http(
            fixture.addr,
            "GET",
            "/v1/streams",
            &[("Authorization", "Bearer backend-secret")],
            None,
        )
        .await
        .status,
        403
    );
    // Stream generation routes MUST enforce signed Ed25519 QoS admission (no bypass).
    for gen_path in ["/v1/streams/s1/resume", "/v1/streams/s1/evaluate"] {
        let missing_proof = send_http(
            fixture.addr,
            "POST",
            gen_path,
            &[
                ("Authorization", "Bearer backend-secret"),
                ("Content-Type", "application/json"),
            ],
            Some(br#"{}"#),
        )
        .await;
        assert!(
            matches!(missing_proof.status, 401 | 403),
            "{gen_path} without signed QoS proof returned {}",
            missing_proof.status
        );
    }

    let base_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hello"}],"max_tokens":2}"#;
    let base_proof = signer.sign(&aud, base_body, "deepseek-v4.1-flash", "flash", "vip");

    // Backend auth runs before proof verification and does not consume the nonce on 401.
    let no_auth = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &base_proof)],
        Some(base_body),
    )
    .await;
    assert_eq!(no_auth.status, 401);

    let wrong_auth = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer wrong"),
            (PROOF_HEADER, &base_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(wrong_auth.status, 401);

    // Missing, duplicate, oversize, or tampered proof fails with 403.
    let missing = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[("Authorization", "Bearer backend-secret")],
        Some(base_body),
    )
    .await;
    assert_eq!(missing.status, 403);

    let dup = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &base_proof),
            (PROOF_HEADER, &base_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(dup.status, 403);

    let huge_proof = "a".repeat(MAX_HEADER_BYTES + 1);
    let oversize_hdr = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &huge_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(oversize_hdr.status, 403);

    // Compressed bodies and x-api-key fail with 400 (without consuming the nonce).
    for encoding in ["gzip", "br", "identity"] {
        let compressed = send_http(
            fixture.addr,
            "POST",
            "/v1/chat/completions",
            &[
                ("Authorization", "Bearer backend-secret"),
                ("Content-Encoding", encoding),
                (PROOF_HEADER, &base_proof),
            ],
            Some(base_body),
        )
        .await;
        assert_eq!(compressed.status, 400, "encoding={encoding}");
    }
    let x_api_key = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            ("x-api-key", "leaked-customer-key"),
            (PROOF_HEADER, &base_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(x_api_key.status, 400);

    // Valid nonstreaming signed request succeeds on stock alias (steering_scale = 0.0).
    let ok = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &base_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));
    let ok_json = ok.json();
    assert_eq!(ok_json["model"], "deepseek-v4.1-flash");
    assert_eq!(ok_json["choices"][0]["message"]["content"], "OK");
    assert!(
        fixture
            .recorded
            .lock()
            .unwrap()
            .iter()
            .any(|s| s.kind == GraphKind::Prefill && s.steering_scales == vec![0.0])
    );

    // Exact replay is rejected with 403.
    let replay = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &base_proof),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(replay.status, 403);

    // Valid streaming SSE signed request succeeds on stock alias (steering_scale = 0.0).
    fixture.recorded.lock().unwrap().clear();
    let stream_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"stream":true}"#;
    let stream_proof = signer.sign(
        &aud,
        stream_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
    );
    let sse = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &stream_proof),
        ],
        Some(stream_body),
    )
    .await;
    assert_eq!(sse.status, 200);
    assert!(
        sse.header("content-type")
            .is_some_and(|ct| ct.contains("text/event-stream")),
        "{:?}",
        sse.headers
    );
    let sse_text = String::from_utf8(sse.body).unwrap();
    assert!(sse_text.contains("deepseek-v4.1-flash"), "{sse_text}");
    assert!(sse_text.contains("\"content\":\"O\""), "{sse_text}");
    assert!(sse_text.contains("\"content\":\"K\""), "{sse_text}");
    assert!(sse_text.contains("[DONE]"), "{sse_text}");
    assert!(
        fixture
            .recorded
            .lock()
            .unwrap()
            .iter()
            .any(|s| s.kind == GraphKind::Prefill && s.steering_scales == vec![0.0])
    );

    // End-to-end signed request on uncensored alias passes auth, Ed25519 verification,
    // and injects the alias's locked steering_scale = 1.0 into ModelRuntime.
    fixture.recorded.lock().unwrap().clear();
    let alias_body = br#"{"model":"DeepSeek-V4.1-Flash-1214-Uncensored","messages":[{"role":"user","content":"hello"}],"max_tokens":2}"#;
    let alias_proof = signer.sign(
        &aud,
        alias_body,
        "DeepSeek-V4.1-Flash-1214-Uncensored",
        "flash-warmind",
        "default",
    );
    let alias_resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &alias_proof),
        ],
        Some(alias_body),
    )
    .await;
    assert_eq!(
        alias_resp.status,
        200,
        "{}",
        String::from_utf8_lossy(&alias_resp.body)
    );
    assert_eq!(
        alias_resp.json()["model"],
        "DeepSeek-V4.1-Flash-1214-Uncensored"
    );
    assert!(
        fixture
            .recorded
            .lock()
            .unwrap()
            .iter()
            .any(|s| s.kind == GraphKind::Prefill && s.steering_scales == vec![1.0])
    );

    // Client-supplied core_parameters override on an aliased signed request is rejected (400).
    let spoof_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hello"}],"max_tokens":2,"core_parameters":{"steering_scale":1.0}}"#;
    let spoof_proof = signer.sign(&aud, spoof_body, "deepseek-v4.1-flash", "flash", "default");
    let spoof_resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &spoof_proof),
        ],
        Some(spoof_body),
    )
    .await;
    assert_eq!(
        spoof_resp.status,
        400,
        "{}",
        String::from_utf8_lossy(&spoof_resp.body)
    );

    // When backend api_key is not configured, Authorization headers are rejected as client credentials.
    let no_key_managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let no_key_fixture = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: None,
        managed: Some(no_key_managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let no_key_aud = send_http(no_key_fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let proof_no_key = signer.sign(&no_key_aud, base_body, "deepseek-v4.1-flash", "flash", "default");
    let leaked_auth = send_http(
        no_key_fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer leaked-client-key"),
            (PROOF_HEADER, &proof_no_key),
        ],
        Some(base_body),
    )
    .await;
    assert_eq!(leaked_auth.status, 400);
}

#[tokio::test]
async fn qos_signed_body_rejects_client_controls_bad_n_beam_search_and_duplicates() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    let bad_request_bodies: &[&[u8]] = &[
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"priority":1}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"qos":{"lane":"vip"}}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"overlay_slot":1}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"core_parameters":{"overlay_slot":1}}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"request_id":"spoof"}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"best_of":2}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"n":2}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"n":1.0}"#,
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}],"use_beam_search":true}"#,
        br#"{"model":"deepseek-v4.1-flash","model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"a"}]}"#,
    ];

    for &body in bad_request_bodies {
        let proof = signer.sign(&aud, body, "deepseek-v4.1-flash", "flash", "default");
        let resp = send_http(
            fixture.addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &proof)],
            Some(body),
        )
        .await;
        assert_eq!(
            resp.status,
            400,
            "body={} got {}",
            String::from_utf8_lossy(body),
            resp.status
        );
    }

    // Signed body model mismatch with claim target returns 403.
    let wrong_model = br#"{"model":"other-model","messages":[{"role":"user","content":"a"}]}"#;
    let proof = signer.sign(&aud, wrong_model, "deepseek-v4.1-flash", "flash", "default");
    let resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &proof)],
        Some(wrong_model),
    )
    .await;
    assert_eq!(resp.status, 403);
    assert!(
        fixture.recorded.lock().unwrap().is_empty(),
        "rejected signed requests must never reach the execution worker"
    );
}

#[tokio::test]
async fn qos_invalid_proof_does_not_wake_sleeping_server_while_valid_proof_wakes() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let sleep = Arc::new(CountingSleepController::new());
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: true,
        sleep_controller: Some(sleep.clone()),
    })
    .await;

    let health = send_http(fixture.addr, "GET", "/health", &[], None).await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["status"], "sleeping");
    let aud = health.header(AUDIENCE_HEADER).unwrap().to_owned();

    let body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"wake"}],"max_tokens":1}"#;
    let bad = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, "invalid.proof")],
        Some(body),
    )
    .await;
    assert_eq!(bad.status, 403);
    assert_eq!(sleep.wake_calls(), 0);

    let proof = signer.sign(&aud, body, "deepseek-v4.1-flash", "flash", "vip");
    let ok = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &proof)],
        Some(body),
    )
    .await;
    assert_eq!(ok.status, 200);
    assert_eq!(sleep.wake_calls(), 1);
}

#[tokio::test]
async fn qos_streaming_upload_caps_chunked_timeouts_abandoned_verify_and_sse_release_permits() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let pause_enabled = Arc::new(AtomicBool::new(false));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let hook_flag = pause_enabled.clone();
    let hook_entered = entered.clone();
    let hook_release = release.clone();

    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::with_limits(
            3,
            1,
            256,
            1024,
            Duration::from_millis(600),
        ),
        before_blocking_verify: Some(Arc::new(move || {
            if hook_flag.load(Ordering::Acquire) {
                hook_entered.wait();
                hook_release.wait();
            }
        })),
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let qos = fixture.state.qos.as_ref().unwrap();

    // 1. Declared Content-Length > max_body_bytes fails with 413 without reading body and releases permits.
    let small_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":1}"#;
    let dummy_proof = signer.sign(&aud, small_body, "deepseek-v4.1-flash", "flash", "default");
    let oversized_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 2048\r\n{PROOF_HEADER}: {dummy_proof}\r\n\r\n"
    );
    let resp_413_cl = send_raw_http(fixture.addr, oversized_head.as_bytes()).await;
    assert_eq!(resp_413_cl.status, 413);
    assert_eq!((qos.uploads.available_total(), qos.uploads.available_large()), (3, 1));

    // 2. Chunked upload (unknown length) exceeding max_body_bytes fails with 413 before buffering.
    let huge_chunk_payload = format!(
        r#"{{"model":"deepseek-v4.1-flash","messages":[{{"role":"user","content":"{}"}}],"max_tokens":1}}"#,
        "x".repeat(1200)
    );
    let huge_bytes = huge_chunk_payload.as_bytes();
    let chunked_over = encode_chunked_chunks(&[&huge_bytes[..200], &huge_bytes[200..]]);
    let resp_413_chunked = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Transfer-Encoding", "chunked"),
            (PROOF_HEADER, &dummy_proof),
        ],
        Some(&chunked_over),
    )
    .await;
    assert_eq!(resp_413_chunked.status, 413);
    assert_eq!((qos.uploads.available_total(), qos.uploads.available_large()), (3, 1));

    // 3. Large upload in flight blocks concurrent declared & chunked large uploads with 503
    //    while allowing a small upload to complete, and timeout releases both permits.
    let large_body = format!(
        r#"{{"model":"deepseek-v4.1-flash","messages":[{{"role":"user","content":"{}"}}],"max_tokens":2}}"#,
        "y".repeat(320)
    );
    let large_bytes = large_body.as_bytes();
    assert!(large_bytes.len() > 256 && large_bytes.len() <= 1024);
    let large_proof_1 = signer.sign(&aud, large_bytes, "deepseek-v4.1-flash", "flash", "default");
    let mut slow_large = TcpStream::connect(fixture.addr).await.unwrap();
    let partial_chunked = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n{PROOF_HEADER}: {large_proof_1}\r\n\r\n{:x}\r\n",
        300
    );
    slow_large.write_all(partial_chunked.as_bytes()).await.unwrap();
    slow_large.write_all(&large_bytes[..300]).await.unwrap();
    slow_large.write_all(b"\r\n").await.unwrap();
    // Wait until the server has read past 256 bytes and acquired the single large permit.
    let deadline = Instant::now() + Duration::from_secs(2);
    while qos.uploads.available_large() != 0 {
        assert!(Instant::now() < deadline, "timed out waiting for large permit acquisition");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(qos.uploads.available_total(), 2);

    // Concurrent declared large upload gets 503 immediately without sending body.
    let large_proof_2 = signer.sign(&aud, large_bytes, "deepseek-v4.1-flash", "flash", "default");
    let decl_503_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n{PROOF_HEADER}: {large_proof_2}\r\n\r\n",
        large_bytes.len()
    );
    let decl_503 = send_raw_http(fixture.addr, decl_503_head.as_bytes()).await;
    assert_eq!(decl_503.status, 503);

    // Concurrent chunked upload crossing 256 bytes gets 503 before buffering the second chunk.
    let chunked_large = encode_chunked_chunks(&[&large_bytes[..150], &large_bytes[150..]]);
    let chunked_503 = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Transfer-Encoding", "chunked"),
            (PROOF_HEADER, &large_proof_2),
        ],
        Some(&chunked_large),
    )
    .await;
    assert_eq!(chunked_503.status, 503);

    // Meanwhile a small upload succeeds.
    let small_ok_proof = signer.sign(&aud, small_body, "deepseek-v4.1-flash", "flash", "default");
    let small_ok = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &small_ok_proof)],
        Some(small_body),
    )
    .await;
    assert_eq!(small_ok.status, 200);

    // Letting the stalled large chunked upload hit read_timeout returns 408 and releases permits.
    let mut timeout_raw = Vec::new();
    slow_large.read_to_end(&mut timeout_raw).await.unwrap();
    let timeout_resp = parse_http_response(&timeout_raw);
    assert_eq!(timeout_resp.status, 408);
    let release_deadline = Instant::now() + Duration::from_secs(2);
    while (qos.uploads.available_total(), qos.uploads.available_large()) != (3, 1) {
        assert!(Instant::now() < release_deadline, "timeout did not release upload permits");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // 4. Abandoned large verification keeps permits until the blocking worker finishes, then releases both.
    pause_enabled.store(true, Ordering::Release);
    let abandoned_proof = signer.sign(&aud, large_bytes, "deepseek-v4.1-flash", "flash", "default");
    let mut abandoned_client = TcpStream::connect(fixture.addr).await.unwrap();
    let req_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n{PROOF_HEADER}: {abandoned_proof}\r\n\r\n",
        large_bytes.len()
    );
    abandoned_client.write_all(req_head.as_bytes()).await.unwrap();
    abandoned_client.write_all(large_bytes).await.unwrap();
    tokio::task::spawn_blocking(move || entered.wait())
        .await
        .unwrap();
    // Disconnect client while blocking verification is still running.
    drop(abandoned_client);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        (qos.uploads.available_total(), qos.uploads.available_large()),
        (2, 0),
        "permits must remain held while abandoned blocking verification still owns the buffer"
    );
    pause_enabled.store(false, Ordering::Release);
    tokio::task::spawn_blocking(move || release.wait())
        .await
        .unwrap();
    let verify_deadline = Instant::now() + Duration::from_secs(2);
    while (qos.uploads.available_total(), qos.uploads.available_large()) != (3, 1) {
        assert!(
            Instant::now() < verify_deadline,
            "abandoned blocking verification must release upload permits on completion"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // 5. Upload permits are NOT retained across SSE streaming.
    fixture.recorded.lock().unwrap().clear();
    fixture.decode_gate.store(false, Ordering::Release);
    let large_sse_body = format!(
        r#"{{"model":"deepseek-v4.1-flash","messages":[{{"role":"user","content":"{}"}}],"max_tokens":2,"stream":true}}"#,
        "z".repeat(320)
    );
    let sse_bytes = large_sse_body.as_bytes();
    let sse_proof = signer.sign(&aud, sse_bytes, "deepseek-v4.1-flash", "flash", "default");
    let sse_addr = fixture.addr;
    let sse_bytes_owned = sse_bytes.to_vec();
    let sse_task = tokio::spawn(async move {
        send_http(
            sse_addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &sse_proof)],
            Some(&sse_bytes_owned),
        )
        .await
    });
    // Wait until prefill ran and decode is blocked (SSE response open).
    let sse_deadline = Instant::now() + Duration::from_secs(2);
    while !fixture
        .recorded
        .lock()
        .unwrap()
        .iter()
        .any(|s| s.kind == GraphKind::Decode)
    {
        assert!(Instant::now() < sse_deadline, "timed out waiting for SSE decode stage");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        (qos.uploads.available_total(), qos.uploads.available_large()),
        (3, 1),
        "upload permits must be released before SSE streaming"
    );
    fixture.decode_gate.store(true, Ordering::Release);
    let sse_resp = sse_task.await.unwrap();
    assert_eq!(sse_resp.status, 200);
    assert!(String::from_utf8_lossy(&sse_resp.body).contains("[DONE]"));
}

#[tokio::test]
async fn qos_unmanaged_mode_preserves_existing_routes_and_unsigned_chat() {
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: None,
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;

    let chat_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let chat = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(chat_body),
    )
    .await;
    assert_eq!(chat.status, 200);
    assert_eq!(chat.json()["choices"][0]["message"]["content"], "OK");

    let cmpl = send_http(
        fixture.addr,
        "POST",
        "/v1/completions",
        &[],
        Some(br#"{"model":"deepseek-v4.1-flash","prompt":"hi","max_tokens":2}"#),
    )
    .await;
    assert_eq!(cmpl.status, 200);

    let show = send_http(
        fixture.addr,
        "POST",
        "/api/show",
        &[("Content-Type", "application/json")],
        Some(br#"{"model":"deepseek-v4.1-flash"}"#),
    )
    .await;
    assert_eq!(show.status, 200);
}

#[tokio::test]
async fn qos_signed_streaming_rejects_worker_conflicts_and_alias_spoofs_before_http_200_without_leaking_claims()
{
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("DeepSeek-V4.1-Flash-1214-Uncensored", "flash-warmind"),
        ],
        1,
    );
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    let subject = "d46dc8838e9546378614d758a72e1bfc";
    let seed_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"seed"}],"max_tokens":1}"#;
    let mut seed_claims = signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    seed_claims["subject"] = json!(subject);
    seed_claims["revision"] = json!(7);
    seed_claims["max_concurrent"] = json!(2);
    let seed_proof = signer.sign_claims(seed_body, &seed_claims);
    let seed_resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &seed_proof)],
        Some(seed_body),
    )
    .await;
    assert_eq!(seed_resp.status, 200);

    // Same-revision conflicting max_concurrent on stream=true must fail with HTTP 409 JSON
    // before committing 200 OK SSE headers, and must not echo signed claim details.
    let stream_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"conflict"}],"max_tokens":2,"stream":true}"#;
    let mut cap_conflict_claims =
        signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    let cap_conflict_nonce = cap_conflict_claims["nonce"].as_str().unwrap().to_owned();
    cap_conflict_claims["subject"] = json!(subject);
    cap_conflict_claims["revision"] = json!(7);
    cap_conflict_claims["max_concurrent"] = json!(1);
    let cap_conflict_proof = signer.sign_claims(stream_body, &cap_conflict_claims);
    let cap_conflict = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &cap_conflict_proof)],
        Some(stream_body),
    )
    .await;
    assert_eq!(
        cap_conflict.status,
        409,
        "{}",
        String::from_utf8_lossy(&cap_conflict.body)
    );
    assert!(
        cap_conflict
            .header("content-type")
            .is_some_and(|ct| ct.contains("application/json") && !ct.contains("text/event-stream")),
        "{:?}",
        cap_conflict.headers
    );
    assert!(cap_conflict.header("x-request-id").is_some());
    assert_eq!(cap_conflict.json()["error"]["code"], "conflict");
    let cap_conflict_text = String::from_utf8(cap_conflict.body).unwrap();
    for forbidden in [
        subject,
        cap_conflict_nonce.as_str(),
        aud.as_str(),
        "max_concurrent",
        "throttle",
    ] {
        assert!(
            !cap_conflict_text.contains(forbidden),
            "conflict response leaked {forbidden:?}: {cap_conflict_text}"
        );
    }

    // Same-revision conflicting rolling throttle window on stream=true also fails with HTTP 409
    // before 200 OK SSE and without exposing throttle-window internals.
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mut window_conflict_claims =
        signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    let window_conflict_nonce = window_conflict_claims["nonce"].as_str().unwrap().to_owned();
    window_conflict_claims["subject"] = json!(subject);
    window_conflict_claims["revision"] = json!(7);
    window_conflict_claims["max_concurrent"] = json!(2);
    window_conflict_claims["rolling_5h"] = json!({"tps": 10, "until": now + 600});
    let window_conflict_proof = signer.sign_claims(stream_body, &window_conflict_claims);
    let window_conflict = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &window_conflict_proof)],
        Some(stream_body),
    )
    .await;
    assert_eq!(
        window_conflict.status,
        409,
        "{}",
        String::from_utf8_lossy(&window_conflict.body)
    );
    assert!(
        window_conflict
            .header("content-type")
            .is_some_and(|ct| ct.contains("application/json") && !ct.contains("text/event-stream")),
        "{:?}",
        window_conflict.headers
    );
    assert_eq!(window_conflict.json()["error"]["code"], "conflict");
    let window_conflict_text = String::from_utf8(window_conflict.body).unwrap();
    for forbidden in [
        subject,
        window_conflict_nonce.as_str(),
        aud.as_str(),
        "rolling",
        "throttle",
        "window",
    ] {
        assert!(
            !window_conflict_text.contains(forbidden),
            "window conflict response leaked {forbidden:?}: {window_conflict_text}"
        );
    }

    // Client-supplied core_parameters spoof on signed stream=true must also return HTTP 400 JSON
    // before committing 200 OK SSE headers.
    let spoof_stream_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"spoof"}],"max_tokens":2,"stream":true,"core_parameters":{"steering_scale":1.0}}"#;
    let spoof_stream_proof = signer.sign(
        &aud,
        spoof_stream_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
    );
    let spoof_stream = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &spoof_stream_proof)],
        Some(spoof_stream_body),
    )
    .await;
    assert_eq!(
        spoof_stream.status,
        400,
        "{}",
        String::from_utf8_lossy(&spoof_stream.body)
    );
    assert!(
        spoof_stream
            .header("content-type")
            .is_some_and(|ct| ct.contains("application/json") && !ct.contains("text/event-stream")),
        "{:?}",
        spoof_stream.headers
    );
    assert!(
        spoof_stream.json()["error"]["message"]
            .as_str()
            .is_some_and(|m| {
                m.contains("core_parameters") || m.contains("invalid signed QoS chat request body")
            }),
        "{}",
        String::from_utf8_lossy(&spoof_stream.body)
    );

    // Unsigned streaming on an unmanaged server stays unaffected.
    let unmanaged = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: None,
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let unsigned_sse = send_http(
        unmanaged.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(stream_body),
    )
    .await;
    assert_eq!(unsigned_sse.status, 200);
    assert!(
        unsigned_sse
            .header("content-type")
            .is_some_and(|ct| ct.contains("text/event-stream")),
        "{:?}",
        unsigned_sse.headers
    );
    let unsigned_text = String::from_utf8(unsigned_sse.body).unwrap();
    assert!(unsigned_text.contains("\"content\":\"O\""), "{unsigned_text}");
    assert!(unsigned_text.contains("\"content\":\"K\""), "{unsigned_text}");
    assert!(unsigned_text.contains("[DONE]"), "{unsigned_text}");
}

#[tokio::test]
async fn qos_signed_streaming_is_cancellation_safe_while_awaiting_worker_admission() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::with_limits(4, 1, 256, 4096, Duration::from_secs(5)),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 4096,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let qos = fixture.state.qos.as_ref().unwrap();
    let subject = "b".repeat(32);

    // Hold Request 1 active on GPU with max_concurrent=1 while paused at Decode.
    fixture.decode_gate.store(false, Ordering::Release);
    let body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hold"}],"max_tokens":2,"stream":true}"#;
    let mut claims_1 = signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    claims_1["subject"] = json!(subject);
    claims_1["max_concurrent"] = json!(1);
    let proof_1 = signer.sign_claims(body, &claims_1);
    let addr = fixture.addr;
    let req1_task = tokio::spawn(async move {
        send_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &proof_1)],
            Some(body),
        )
        .await
    });
    let decode_deadline = Instant::now() + Duration::from_secs(2);
    while !fixture
        .recorded
        .lock()
        .unwrap()
        .iter()
        .any(|s| s.kind == GraphKind::Decode)
    {
        assert!(Instant::now() < decode_deadline, "timed out waiting for Request 1 decode");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Request 2 for the same scope (max_concurrent=1) must suspend in await_admission
    // before committing HTTP 200 SSE headers, without holding upload permits.
    let mut claims_2 = signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    claims_2["subject"] = json!(subject);
    claims_2["max_concurrent"] = json!(1);
    let proof_2 = signer.sign_claims(body, &claims_2);
    let req2 = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(PROOF_HEADER, &proof_2)
        .header("content-length", body.len().to_string())
        .body(axum::body::Body::from(body.to_vec()))
        .unwrap();
    let req2_state = fixture.state.clone();
    let req2_task = tokio::spawn(async move {
        chat_completions(axum::extract::State(req2_state), req2).await
    });

    let wait_deadline = Instant::now() + Duration::from_secs(2);
    while fixture.state.ingress_slots.available_permits() != fixture.state.ingress_capacity - 2 {
        assert!(
            Instant::now() < wait_deadline,
            "timed out waiting for Request 2 to acquire ingress and block in await_admission"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(40)).await;
    assert!(
        !req2_task.is_finished(),
        "signed streaming request blocked by max_concurrent must not commit 200 OK before admission"
    );
    assert_eq!(
        (qos.uploads.available_total(), qos.uploads.available_large()),
        (4, 1),
        "upload permits must not be held while awaiting worker admission"
    );

    // Abort Request 2 mid-await_admission and verify ingress and worker capacity recover cleanly.
    req2_task.abort();
    let _ = req2_task.await;
    let cancel_deadline = Instant::now() + Duration::from_secs(2);
    while fixture.state.ingress_slots.available_permits() != fixture.state.ingress_capacity - 1 {
        assert!(
            Instant::now() < cancel_deadline,
            "cancelled signed streaming admission did not release ingress permit"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // Request 1 finishes cleanly once decode resumes, and a third request for the same scope succeeds.
    fixture.decode_gate.store(true, Ordering::Release);
    let resp1 = req1_task.await.unwrap();
    assert_eq!(resp1.status, 200);
    let resp1_text = String::from_utf8(resp1.body).unwrap();
    assert!(resp1_text.contains("\"content\":\"O\""), "{resp1_text}");
    assert!(resp1_text.contains("\"content\":\"K\""), "{resp1_text}");
    assert!(resp1_text.contains("[DONE]"), "{resp1_text}");

    let drain_deadline = Instant::now() + Duration::from_secs(2);
    while fixture.state.ingress_slots.available_permits() != fixture.state.ingress_capacity {
        assert!(
            Instant::now() < drain_deadline,
            "Request 1 did not release ingress permit after completion"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let mut claims_3 = signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    claims_3["subject"] = json!(subject);
    claims_3["max_concurrent"] = json!(1);
    let proof_3 = signer.sign_claims(body, &claims_3);
    let resp3 = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &proof_3)],
        Some(body),
    )
    .await;
    assert_eq!(resp3.status, 200);
    assert!(String::from_utf8_lossy(&resp3.body).contains("[DONE]"));
}

#[tokio::test]
async fn qos_authenticated_zero_generation_and_unsupported_shapes_fail_before_dispatch() {
    use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};

    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let processor = Arc::new(
        ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap(),
    );
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture_with_extras(
        FixtureOptions {
            aliases: false,
            api_key: None,
            managed: Some(managed),
            max_body_bytes: 1024 * 1024,
            wake_on_request: false,
            sleep_controller: None,
        },
        Some(processor.clone()),
        None,
    )
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    let png_url = png_data_url(200, 200);
    let zero_with_image = json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": png_url}}
            ]
        }],
        "max_tokens": 0
    })
    .to_string();

    let rejected_bodies: Vec<Vec<u8>> = vec![
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#.to_vec(),
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":0,"stream":true}"#.to_vec(),
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}"#.to_vec(),
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0,"stream":true}"#.to_vec(),
        zero_with_image.into_bytes(),
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":2147483648}"#.to_vec(),
    ];

    for body in &rejected_bodies {
        let proof = signer.sign(&aud, body, "deepseek-v4.1-flash", "flash", "default");
        let resp = send_http(
            fixture.addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &proof)],
            Some(body),
        )
        .await;
        assert_eq!(
            resp.status,
            400,
            "body={} got {} ({})",
            String::from_utf8_lossy(body),
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
        assert!(
            resp.header("content-type")
                .is_none_or(|ct| !ct.contains("text/event-stream")),
            "{:?}",
            resp.headers
        );
    }
    assert!(
        fixture.recorded.lock().unwrap().is_empty(),
        "authenticated zero-generation and oversize-limit requests must fail before worker dispatch"
    );
    assert_eq!(
        processor.preparation_counts().decoded_images,
        0,
        "authenticated zero-generation requests must reject before image decoding"
    );

    // Defensive zero thinking_token_budget must also fail closed on signed requests rather
    // than dropping Grant into a 200 OK zero-generation response.
    let zero_budget_managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let zero_budget_fixture = spawn_fixture_with_extras(
        FixtureOptions {
            aliases: false,
            api_key: None,
            managed: Some(zero_budget_managed),
            max_body_bytes: 1024 * 1024,
            wake_on_request: false,
            sleep_controller: None,
        },
        None,
        Some(0),
    )
    .await;
    let zb_aud = send_http(zero_budget_fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    for body in [
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#.as_slice(),
        br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"stream":true}"#.as_slice(),
    ] {
        let proof = signer.sign(&zb_aud, body, "deepseek-v4.1-flash", "flash", "default");
        let resp = send_http(
            zero_budget_fixture.addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &proof)],
            Some(body),
        )
        .await;
        assert_eq!(
            resp.status,
            400,
            "{}",
            String::from_utf8_lossy(&resp.body)
        );
    }
    assert!(zero_budget_fixture.recorded.lock().unwrap().is_empty());

    // Unmanaged raw Completions max_tokens=0 stays unaffected.
    let unmanaged = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: None,
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let cmpl_zero = send_http(
        unmanaged.addr,
        "POST",
        "/v1/completions",
        &[],
        Some(br#"{"model":"deepseek-v4.1-flash","prompt":"hi","max_tokens":0}"#),
    )
    .await;
    assert_eq!(cmpl_zero.status, 200);
}

#[tokio::test]
async fn qos_preflight_header_rejects_bad_headers_before_acquiring_upload_permits() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::with_limits(2, 1, 256, 4096, Duration::from_secs(5)),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 4096,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let qos = fixture.state.qos.as_ref().unwrap();

    // Commit one valid proof so its live nonce is recorded in the replay store.
    let small_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"seed"}],"max_tokens":1}"#;
    let replayed_proof = signer.sign(&aud, small_body, "deepseek-v4.1-flash", "flash", "default");
    let seed = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &replayed_proof)],
        Some(small_body),
    )
    .await;
    assert_eq!(seed.status, 200);

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mut expired_claims = signer.base_claims(&aud, "deepseek-v4.1-flash", "flash", "default");
    expired_claims["iat"] = json!(now.saturating_sub(60));
    expired_claims["exp"] = json!(now.saturating_sub(10));
    let expired_proof = signer.sign_claims(small_body, &expired_claims);

    let wrong_aud_claims =
        signer.base_claims(&"0".repeat(32), "deepseek-v4.1-flash", "flash", "default");
    let wrong_aud_proof = signer.sign_claims(small_body, &wrong_aud_claims);

    let bad_headers: [(&str, &str); 4] = [
        ("malformed", "not-a-valid-header"),
        ("expired", expired_proof.as_str()),
        ("wrong_aud", wrong_aud_proof.as_str()),
        ("replayed", replayed_proof.as_str()),
    ];

    // Header-only large upload requests with bad headers fail immediately with 403
    // without buffering body bytes or holding upload permits.
    for (label, header_value) in bad_headers {
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 512\r\n{PROOF_HEADER}: {header_value}\r\n\r\n"
        );
        let resp = send_raw_http(fixture.addr, head.as_bytes()).await;
        assert_eq!(resp.status, 403, "case={label}");
        assert_eq!(
            (qos.uploads.available_total(), qos.uploads.available_large()),
            (2, 1),
            "case={label} must not retain upload permits"
        );
    }

    // Saturate all total (2) and large (1) upload permits with two slow valid-header chunked
    // uploads so any handler reaching try_acquire() returns 503.
    let large_body = format!(
        r#"{{"model":"deepseek-v4.1-flash","messages":[{{"role":"user","content":"{}"}}],"max_tokens":2}}"#,
        "p".repeat(320)
    );
    let large_bytes = large_body.as_bytes();
    assert!(large_bytes.len() > 256);

    let slow_small_proof = signer.sign(&aud, small_body, "deepseek-v4.1-flash", "flash", "default");
    let mut slow_small = TcpStream::connect(fixture.addr).await.unwrap();
    let slow_small_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n{PROOF_HEADER}: {slow_small_proof}\r\n\r\n{:x}\r\n",
        16
    );
    slow_small.write_all(slow_small_head.as_bytes()).await.unwrap();
    slow_small.write_all(&small_body[..16]).await.unwrap();
    slow_small.write_all(b"\r\n").await.unwrap();

    let slow_large_proof = signer.sign(&aud, large_bytes, "deepseek-v4.1-flash", "flash", "default");
    let mut slow_large = TcpStream::connect(fixture.addr).await.unwrap();
    let slow_large_head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n{PROOF_HEADER}: {slow_large_proof}\r\n\r\n{:x}\r\n",
        300
    );
    slow_large.write_all(slow_large_head.as_bytes()).await.unwrap();
    slow_large.write_all(&large_bytes[..300]).await.unwrap();
    slow_large.write_all(b"\r\n").await.unwrap();

    let sat_deadline = Instant::now() + Duration::from_secs(2);
    while (qos.uploads.available_total(), qos.uploads.available_large()) != (0, 0) {
        assert!(Instant::now() < sat_deadline, "timed out saturating upload limiter");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    // A valid-header request fails 503 because all upload slots are saturated.
    let valid_while_full = signer.sign(&aud, small_body, "deepseek-v4.1-flash", "flash", "default");
    let full_resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &valid_while_full)],
        Some(small_body),
    )
    .await;
    assert_eq!(full_resp.status, 503);

    // Every bad header still fails 403 before try_acquire(), never 503.
    for (label, header_value) in bad_headers {
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 512\r\n{PROOF_HEADER}: {header_value}\r\n\r\n"
        );
        let resp = send_raw_http(fixture.addr, head.as_bytes()).await;
        assert_eq!(
            resp.status, 403,
            "case={label} must reject in preflight_header before upload permit acquisition"
        );
    }

    // Closing the stalled uploads releases permits and lets a valid large upload complete 200 OK.
    drop(slow_small);
    drop(slow_large);
    let release_deadline = Instant::now() + Duration::from_secs(2);
    while (qos.uploads.available_total(), qos.uploads.available_large()) != (2, 1) {
        assert!(Instant::now() < release_deadline, "timed out releasing upload permits");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let ok_large_proof = signer.sign(&aud, large_bytes, "deepseek-v4.1-flash", "flash", "default");
    let ok_large = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &ok_large_proof)],
        Some(large_bytes),
    )
    .await;
    assert_eq!(ok_large.status, 200);
    assert_eq!(ok_large.json()["choices"][0]["message"]["content"], "OK");
}

#[tokio::test]
async fn qos_signed_multimodal_vision_preserves_exact_bytes_and_reaches_image_decoder() {
    use crate::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};

    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let processor = Arc::new(
        ImageProcessor::load(ImageSettings::Deepseek4 {}, ImageLimits::default()).unwrap(),
    );
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::with_limits(3, 1, 256, 64 * 1024, Duration::from_secs(5)),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture_with_extras(
        FixtureOptions {
            aliases: false,
            api_key: None,
            managed: Some(managed),
            max_body_bytes: 64 * 1024,
            wake_on_request: false,
            sleep_controller: None,
        },
        Some(processor.clone()),
        None,
    )
    .await;
    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let qos = fixture.state.qos.as_ref().unwrap();

    let png_url = png_data_url(200, 200);
    let vision_body = json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe ".repeat(32)},
                {"type": "image_url", "image_url": {"url": png_url}}
            ]
        }],
        "max_tokens": 2
    })
    .to_string();
    let vision_bytes = vision_body.as_bytes();
    assert!(
        vision_bytes.len() > 256,
        "multimodal vision payload should exercise the large-upload verification path"
    );

    // Valid signed multimodal request passes preflight, large-upload promotion, exact-byte
    // Ed25519 verification, chat decoding, and real PNG image decoding in describe_images.
    let proof = signer.sign(&aud, vision_bytes, "deepseek-v4.1-flash", "flash", "default");
    let resp = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &proof)],
        Some(vision_bytes),
    )
    .await;
    assert_eq!(
        resp.status,
        400,
        "{}",
        String::from_utf8_lossy(&resp.body)
    );
    assert!(
        resp.json()["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("prepared input contract has no image layout")),
        "{}",
        String::from_utf8_lossy(&resp.body)
    );
    assert_eq!(
        processor.preparation_counts().decoded_images,
        1,
        "signed multimodal PNG must pass exact-byte proof and reach real image decoding"
    );
    assert_eq!(
        (qos.uploads.available_total(), qos.uploads.available_large()),
        (3, 1)
    );

    // Tampering one byte of the signed multimodal body with a fresh nonce fails 403 before
    // reaching image decoding.
    let tamper_proof = signer.sign(&aud, vision_bytes, "deepseek-v4.1-flash", "flash", "default");
    let tampered_body = vision_body.replacen("describe", "Describe", 1);
    let tampered = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &tamper_proof)],
        Some(tampered_body.as_bytes()),
    )
    .await;
    assert_eq!(tampered.status, 403);
    assert_eq!(
        processor.preparation_counts().decoded_images,
        1,
        "tampered multimodal body must be rejected before image decoding"
    );
    assert_eq!(
        (qos.uploads.available_total(), qos.uploads.available_large()),
        (3, 1)
    );
}

#[tokio::test]
async fn qos_forbids_core_parameters_before_nonce_commit_and_wake_and_rejects_duplicate_auth() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);

    // 1. Unaliased server whose core declares steering_scale rejects client core_parameters (400)
    //    without committing the nonce or executing on the worker.
    let unaliased_managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let unaliased = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: Some("backend-secret".into()),
        managed: Some(unaliased_managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let aud = send_http(unaliased.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    let spoof_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"spoof"}],"max_tokens":2,"core_parameters":{"steering_scale":1.0}}"#;
    let fixed_nonce = "0000000000000000000000000000c0de";
    let spoof_proof = signer.sign_with_nonce(
        &aud,
        spoof_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
        fixed_nonce,
    );
    let spoof_resp = send_http(
        unaliased.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &spoof_proof),
        ],
        Some(spoof_body),
    )
    .await;
    assert_eq!(spoof_resp.status, 400);
    assert!(
        unaliased.recorded.lock().unwrap().is_empty(),
        "rejected core_parameters must never reach worker execution"
    );

    // 2. Duplicate Authorization and Proxy-Authorization headers fail closed before nonce commit.
    let clean_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"ok"}],"max_tokens":2}"#;
    let clean_proof = signer.sign_with_nonce(
        &aud,
        clean_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
        fixed_nonce,
    );
    let dup_auth = send_http(
        unaliased.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            ("Authorization", "Bearer leaked-client-key"),
            (PROOF_HEADER, &clean_proof),
        ],
        Some(clean_body),
    )
    .await;
    assert!(
        matches!(dup_auth.status, 400 | 401),
        "duplicate Authorization must be rejected, got {}",
        dup_auth.status
    );
    let proxy_auth = send_http(
        unaliased.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            ("Proxy-Authorization", "Basic Zm9vOmJhcg=="),
            (PROOF_HEADER, &clean_proof),
        ],
        Some(clean_body),
    )
    .await;
    assert_eq!(proxy_auth.status, 400);

    // Exact same nonce still succeeds on a clean request, proving neither rejection burned it.
    let ok = send_http(
        unaliased.addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer backend-secret"),
            (PROOF_HEADER, &clean_proof),
        ],
        Some(clean_body),
    )
    .await;
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));

    // 3. Sleeping aliased server with wake_on_request rejects core_parameters with 400 without
    //    waking the sleeping GPU cluster or burning the nonce.
    let sleep_ctrl = Arc::new(CountingSleepController::new());
    let aliased_verifier = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("deepseek-v4.1-flash-uncensored", "flash-warmind"),
        ],
        1,
    );
    let sleeping_managed = ManagedQos {
        gate: Arc::new(Gate::new(&aliased_verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((aliased_verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let sleeping = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: None,
        managed: Some(sleeping_managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: true,
        sleep_controller: Some(sleep_ctrl.clone()),
    })
    .await;
    let sleep_aud = send_http(sleeping.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let sleep_spoof_proof = signer.sign_with_nonce(
        &sleep_aud,
        spoof_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
        fixed_nonce,
    );
    let sleep_spoof = send_http(
        sleeping.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &sleep_spoof_proof)],
        Some(spoof_body),
    )
    .await;
    assert_eq!(sleep_spoof.status, 400);
    assert_eq!(
        sleep_ctrl.wake_calls(),
        0,
        "rejected core_parameters must not trigger GPU auto-wake"
    );
    let sleep_clean_proof = signer.sign_with_nonce(
        &sleep_aud,
        clean_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
        fixed_nonce,
    );
    let woken = send_http(
        sleeping.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &sleep_clean_proof)],
        Some(clean_body),
    )
    .await;
    assert_eq!(woken.status, 200, "{}", String::from_utf8_lossy(&woken.body));
    assert_eq!(sleep_ctrl.wake_calls(), 1);
}

#[tokio::test]
async fn qos_http_ingress_discounts_in_flight_vip_permits_for_ordinary_traffic() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new((verifier).targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    // Simulate max_active = 2, queue_capacity = 0 (ingress_capacity = 2, vip_slots = 1)
    // by consuming 6 of the 8 default ingress permits so 2 effective seats remain.
    let mut held = Vec::new();
    for _ in 0..6 {
        held.push(fixture.state.ingress_slots.clone().try_acquire_owned().unwrap());
    }
    assert_eq!(fixture.state.ingress_slots.available_permits(), 2);
    // Use `acquire_ingress_slot_for_lane` directly on a dedicated state with ingress_capacity = 2.
    let (dir, bootstrap, manifest) = build_bootstrap_pair(false);
    let _dir = dir;
    let frontend = Arc::new(bootstrap.frontend);
    let capabilities = Arc::new(
        CoreCapabilities::from_contract(&bootstrap.model.contract, &manifest).unwrap(),
    );
    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            bootstrap.model.contract.vocabulary,
            &bootstrap.model.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let decode_gate = Arc::new(AtomicBool::new(true));
    let runtime = Arc::new(
        ModelRuntime::start_with_executor(
            manifest,
            bootstrap.model,
            16,
            64,
            frontend.clone(),
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| Ok(MockTextExecutor::new(exec_manifest, recorded, decode_gate)),
        )
        .unwrap(),
    );
    let test_aliases = ModelAliases::empty_for_test(
        runtime.config(),
        capabilities.clone(),
        &["deepseek-v4.1-flash".to_owned()],
    );
    let state = HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: runtime,
            grammar: Some(grammar),
        },
        capabilities,
        frontend,
        images: None,
        frontend_slots: Arc::new(Semaphore::new(2)),
        ingress_slots: Arc::new(Semaphore::new(2)),
        websockets: Arc::default(),
        control_slots: Arc::new(Semaphore::new(16)),
        telemetry_slots: Arc::new(Semaphore::new(16)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 2,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: false,
        owner_header: None,
        enable_grpc_continuations: false,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: vec!["deepseek-v4.1-flash".to_owned()],
        thinking_token_budget: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "deepseek-v4.1-flash".into(),
        aliases: test_aliases,
        overlays: crate::server::overlays::OverlayManager::empty(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: Default::default(),
        shutdown_tx: watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        qos: Some(ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024))),
    };

    let model = state.runtime.as_text().unwrap();

    // Case 1: 1 active VIP seated on the worker satisfies vip_slots=1, so Default takes seat 2/2.
    let vip_p = crate::server::acquire_ingress_slot_for_lane(&state, Some(true)).unwrap();
    model.set_active_vip_count_for_test(1);
    let def_p = crate::server::acquire_ingress_slot_for_lane(&state, Some(false))
        .expect("ordinary request must take the 2nd seat once VIP seat is actively seated");
    // Now all 2 seats are full -> 3rd request rejected with 429.
    assert_eq!(
        crate::server::acquire_ingress_slot_for_lane(&state, Some(true))
            .unwrap_err()
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    model.set_active_vip_count_for_test(0);
    drop((vip_p, def_p));

    // Case 2: Holding 1 Default permit leaves only the 1 reserved VIP seat -> 2nd Default gets 429,
    // while VIP succeeds.
    let d1_p = crate::server::acquire_ingress_slot_for_lane(&state, Some(false)).unwrap();
    assert_eq!(
        crate::server::acquire_ingress_slot_for_lane(&state, Some(false))
            .unwrap_err()
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    let v2_p = crate::server::acquire_ingress_slot_for_lane(&state, Some(true))
        .expect("VIP must claim the reserved VIP seat");
    drop((d1_p, v2_p));

    // Case 3 (W1B-01 Reproducer A): max_active=2, queue_capacity=1 (ingress_capacity=3), vip_slots=1.
    // D1 active + V1 queued/preparing (active_vips=0): D2 must get 429 so runnable V2 claims 3/3.
    let mut state_q = state;
    state_q.ingress_slots = Arc::new(Semaphore::new(3));
    state_q.ingress_capacity = 3;
    let d1 = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(false)).unwrap();
    let v1_queued = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(true)).unwrap();
    assert_eq!(
        crate::server::acquire_ingress_slot_for_lane(&state_q, Some(false))
            .unwrap_err()
            .0,
        StatusCode::TOO_MANY_REQUESTS,
        "queued/preparing VIP must not let ordinary traffic consume reserved VIP ingress headroom"
    );
    let v2 = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(true))
        .expect("runnable VIP must still be admitted into reserved headroom");
    drop((d1, v1_queued, v2));

    // Case 4 (W1B-01 Reproducer B): max_active=3, queue_capacity=1 (ingress_capacity=4), vip_slots=2.
    // VA1 active (active_vips=1) + VA2 queued + D1 active: D2 must get 429 so VB1 claims 4/4.
    state_q.ingress_slots = Arc::new(Semaphore::new(4));
    state_q.ingress_capacity = 4;
    let verifier2 = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 2);
    state_q.qos = Some(ManagedQos::for_test(&verifier2, UploadLimiter::new(1024 * 1024)));
    let va1 = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(true)).unwrap();
    state_q.runtime.as_text().unwrap().set_active_vip_count_for_test(1);
    let va2_queued = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(true)).unwrap();
    let d1b = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(false)).unwrap();
    assert_eq!(
        crate::server::acquire_ingress_slot_for_lane(&state_q, Some(false))
            .unwrap_err()
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    let vb1 = crate::server::acquire_ingress_slot_for_lane(&state_q, Some(true))
        .expect("second VIP must claim the 2nd reserved VIP permit");
    state_q.runtime.as_text().unwrap().set_active_vip_count_for_test(0);
    drop((va1, va2_queued, d1b, vb1, held));
}

#[tokio::test]
async fn qos_main_port_lockdown_and_canonical_loopback_admin_bind_guards() {
    let (_dir, bootstrap, manifest) = build_bootstrap_pair(true);
    let model = bootstrap.model;
    let capabilities = CoreCapabilities::from_contract(&model.contract, &manifest).unwrap();
    let signer = TestSigner::new();
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let aliases = build_test_aliases(&model, Arc::new(capabilities.clone()), &served_names);
    let verifier = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("DeepSeek-V4.1-Flash-1214-Uncensored", "flash-warmind"),
        ],
        1,
    );

    // 1. Canonical loopback `[::ffff:127.0.0.1]` is accepted; mapped non-loopback is rejected.
    let mut cfg = ServerConfig {
        bind: "[::ffff:127.0.0.1]:8000".parse().unwrap(),
        served_names: served_names.clone(),
        ..Default::default()
    };
    validate_startup(&verifier, &cfg, &model, &capabilities, &aliases).unwrap();

    cfg.bind = "[::ffff:192.168.1.5]:8000".parse().unwrap();
    let err = validate_startup(&verifier, &cfg, &model, &capabilities, &aliases)
        .unwrap_err()
        .to_string();
    assert!(err.contains("loopback"), "{err}");

    // 2. admin_bind pre-bind collision (exact AND canonical IPv4-mapped) fails closed.
    cfg.bind = "127.0.0.1:8000".parse().unwrap();
    cfg.admin_api_key = Some("admin-secret".into());
    for colliding in ["127.0.0.1:8000", "[::ffff:127.0.0.1]:8000"] {
        cfg.admin_bind = Some(colliding.parse().unwrap());
        let err = validate_startup(&verifier, &cfg, &model, &capabilities, &aliases)
            .unwrap_err()
            .to_string();
        assert!(err.contains("cannot share a socket"), "{colliding}: {err}");
    }

    // 3. admin_bind without admin_api_key fails closed even if allow_unauthenticated_admin is true.
    cfg.admin_bind = Some("127.0.0.1:8001".parse().unwrap());
    cfg.admin_api_key = None;
    cfg.allow_unauthenticated_admin = true;
    let err = validate_startup(&verifier, &cfg, &model, &capabilities, &aliases)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--admin-api-key-file"), "{err}");

    // 4. Distinct loopback admin_bind WITH admin_api_key passes pre-bind validation,
    //    and ephemeral `:0` on both bind and admin_bind is also accepted pre-bind.
    cfg.admin_api_key = Some("admin-secret".into());
    validate_startup(&verifier, &cfg, &model, &capabilities, &aliases).unwrap();
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    cfg.admin_bind = Some("127.0.0.1:0".parse().unwrap());
    validate_startup(&verifier, &cfg, &model, &capabilities, &aliases).unwrap();

    // 5. On the live main QoS listener (with real ConnectInfo<PeerAddr> from listener::serve_http
    //    and AdminListenerEnabled(false)), ALL /admin/* and control routes return 404 even when
    //    presenting the valid admin API key from loopback!
    let managed = ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024));
    let fixture = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: Some("serving-secret".into()),
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    // Also mount via real listener::serve_http to confirm ConnectInfo<PeerAddr> + AdminListenerEnabled(false).
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let real_addr = tcp.local_addr().unwrap();
    let http_listener = crate::server::listener::HttpListener::with_limits(tcp, false, 64);
    let main_app = router(fixture.state.clone(), &served_names, 1024 * 1024)
        .layer(axum::Extension(crate::server::AdminListenerEnabled(false)));
    let real_serving = tokio::spawn(async move {
        let _ = crate::server::listener::serve_http(http_listener, main_app, std::future::pending())
            .await;
    });

    let admin_cases: &[(&str, &str, Option<&[u8]>)] = &[
        ("GET", "/admin/loras", None),
        ("POST", "/admin/loras", Some(b"{}")),
        ("PATCH", "/admin/loras/foo", Some(b"{}")),
        ("DELETE", "/admin/loras/foo", None),
        ("GET", "/admin/steering", None),
        ("POST", "/admin/steering", Some(b"{}")),
        ("GET", "/admin/router_bias", None),
        ("GET", "/admin/engram_overlay", None),
        ("GET", "/admin/lexotomy", None),
        ("GET", "/admin/observatory/info", None),
        ("POST", "/admin/observatory/teacher_forced_eval", Some(b"{}")),
        ("GET", "/admin/traces", None),
        ("GET", "/v1/sleep", None),
        ("POST", "/v1/sleep", Some(b"{}")),
        ("POST", "/v1/wake_up", Some(b"{}")),
        ("POST", "/v1/cache/reset", Some(b"{}")),
        ("GET", "/v1/worker", None),
    ];
    for &(method, path, body) in admin_cases {
        let resp = send_http(
            real_addr,
            method,
            path,
            &[("Authorization", "Bearer admin-secret")],
            body,
        )
        .await;
        assert_eq!(
            resp.status,
            404,
            "{method} {path} on main QoS port must return 404, got {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
    }
    real_serving.abort();
    fixture.serving.abort();
}

#[tokio::test]
async fn qos_pre_nonce_burn_rejects_n9_n10_and_lab_fields_without_waking() {
    let signer = TestSigner::new();
    let sleep_ctrl = Arc::new(CountingSleepController::new());
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024));
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: true,
        sleep_controller: Some(sleep_ctrl.clone()),
    })
    .await;

    let aud = send_http(fixture.addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    // Reuse one single nonce across EVERY forbidden/malformed payload below:
    // none of them may burn the nonce OR wake the sleeping server.
    let shared_nonce = signer.next_nonce();
    let n10_nested = format!(
        "{{\"model\":\"deepseek-v4.1-flash\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"metadata\":{}0{}}}",
        "[".repeat(70),
        "]".repeat(70)
    );
    let cases: &[(&str, Vec<u8>)] = &[
        (
            "untrusted_spans",
            serde_json::to_vec(&json!({
                "model": "deepseek-v4.1-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "untrusted_spans": [[0, 1]],
                "max_tokens": 4
            }))
            .unwrap(),
        ),
        (
            "untrusted_image_indices",
            serde_json::to_vec(&json!({
                "model": "deepseek-v4.1-flash",
                "messages": [{"role": "user", "content": "hi"}],
                "untrusted_image_indices": [0],
                "max_tokens": 4
            }))
            .unwrap(),
        ),
        (
            "n9_raw_value_literal",
            br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"extra":{"$serde_json::private::RawValue":"1"}}"#
                .to_vec(),
        ),
        (
            "n9_raw_value_escaped",
            br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"extra":{"\u0024serde_json::private::RawValue":"1"}}"#
                .to_vec(),
        ),
        ("n10_depth_gt_64", n10_nested.into_bytes()),
    ];

    for (label, body) in cases {
        let proof = signer.sign_with_nonce(
            &aud,
            body,
            "deepseek-v4.1-flash",
            "flash",
            "default",
            &shared_nonce,
        );
        let resp = send_http(
            fixture.addr,
            "POST",
            "/v1/chat/completions",
            &[(PROOF_HEADER, &proof)],
            Some(body),
        )
        .await;
        assert_eq!(
            resp.status,
            400,
            "{label} must fail closed with 400 before nonce burn, got {}: {}",
            resp.status,
            String::from_utf8_lossy(&resp.body)
        );
        assert_eq!(
            sleep_ctrl.wake_calls(),
            0,
            "{label} must not wake sleeping server"
        );
    }

    // Reusing the exact same nonce on a valid request succeeds and wakes the server once.
    let clean_body = serde_json::to_vec(&json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": 2
    }))
    .unwrap();
    let clean_proof = signer.sign_with_nonce(
        &aud,
        &clean_body,
        "deepseek-v4.1-flash",
        "flash",
        "default",
        &shared_nonce,
    );
    let ok = send_http(
        fixture.addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &clean_proof)],
        Some(&clean_body),
    )
    .await;
    assert_eq!(ok.status, 200, "{}", String::from_utf8_lossy(&ok.body));
    assert_eq!(sleep_ctrl.wake_calls(), 1);
}

#[tokio::test]
async fn qos_signed_subject_isolates_prefix_cache_ignores_owner_header_and_honors_no_store() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let (_dir, bootstrap, manifest) = build_bootstrap_pair(false);
    let frontend = Arc::new(bootstrap.frontend);
    let capabilities = Arc::new(
        CoreCapabilities::from_contract(&bootstrap.model.contract, &manifest).unwrap(),
    );
    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            bootstrap.model.contract.vocabulary,
            &bootstrap.model.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let decode_gate = Arc::new(AtomicBool::new(true));
    let recorded_exec = recorded.clone();
    let gate_exec = decode_gate.clone();
    let runtime = Arc::new(
        ModelRuntime::start_with_executor(
            manifest,
            bootstrap.model,
            16,
            64,
            frontend.clone(),
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| Ok(MockTextExecutor::new(exec_manifest, recorded_exec, gate_exec)),
        )
        .unwrap(),
    );
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let aliases = ModelAliases::empty_for_test(runtime.config(), capabilities.clone(), &served_names);
    let state = Arc::new(HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: runtime.clone(),
            grammar: Some(grammar),
        },
        capabilities,
        frontend,
        images: None,
        frontend_slots: Arc::new(Semaphore::new(2)),
        ingress_slots: Arc::new(Semaphore::new(8)),
        websockets: Arc::default(),
        control_slots: Arc::new(Semaphore::new(16)),
        telemetry_slots: Arc::new(Semaphore::new(16)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: None,
        allowed_origins: Vec::new(),
        admin_api_key: None,
        allow_unauthenticated_admin: false,
        // Even with --owner-header configured, Signed QoS MUST use grant.scope.subject only!
        owner_header: Some(axum::http::header::HeaderName::from_static("x-flare-owner")),
        enable_grpc_continuations: false,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: served_names.clone(),
        thinking_token_budget: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "deepseek-v4.1-flash".into(),
        aliases,
        overlays: crate::server::overlays::OverlayManager::empty(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: Default::default(),
        shutdown_tx: watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        qos: Some(ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024))),
    });
    let app = router(state.clone(), &served_names, 1024 * 1024)
        .layer(axum::Extension(crate::server::AdminListenerEnabled(false)));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let aud = send_http(addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();

    // Long prompt (>= 256 tokens) so a full page checkpoint is published when caching is allowed.
    let long_prompt = "abcdefgh".repeat(40);
    let body = serde_json::to_vec(&json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": long_prompt}],
        "max_tokens": 2
    }))
    .unwrap();

    let cached_of = |resp: &HttpResponse| -> u64 {
        resp.json()["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
    };

    let alice_sub = "11".repeat(16);
    let bob_sub = "22".repeat(16);

    // 1. Alice sends Cache-Control: no-store -> must NOT write to the prefix cache.
    let p1 = signer.sign_for_subject(&aud, &body, "deepseek-v4.1-flash", "flash", "default", &alice_sub);
    let r1 = send_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &p1), ("Cache-Control", "no-store")],
        Some(&body),
    )
    .await;
    assert_eq!(r1.status, 200, "{}", String::from_utf8_lossy(&r1.body));
    assert_eq!(cached_of(&r1), 0);

    // 2. Alice repeats normally -> still 0 cached tokens (proving r1's no-store was honored),
    //    and now writes the checkpoint under Alice's signed subject.
    let p2 = signer.sign_for_subject(&aud, &body, "deepseek-v4.1-flash", "flash", "default", &alice_sub);
    let r2 = send_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &p2)],
        Some(&body),
    )
    .await;
    assert_eq!(r2.status, 200, "{}", String::from_utf8_lossy(&r2.body));
    assert_eq!(
        cached_of(&r2),
        0,
        "Cache-Control: no-store must prevent populating GPU prefix cache"
    );

    // 3. Alice repeats again -> MUST hit Alice's cached prefix!
    let p3 = signer.sign_for_subject(&aud, &body, "deepseek-v4.1-flash", "flash", "default", &alice_sub);
    let r3 = send_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &p3)],
        Some(&body),
    )
    .await;
    assert_eq!(r3.status, 200, "{}", String::from_utf8_lossy(&r3.body));
    assert!(
        cached_of(&r3) > 0,
        "same signed subject must hit prefix cache, got {}",
        String::from_utf8_lossy(&r3.body)
    );

    // 4. Bob sends the exact same prompt AND spoofs `X-Flare-Owner: <alice>` ->
    //    MUST get 0 cached tokens (CallerOwner::from_signed_subject isolates tenants!).
    let p4 = signer.sign_for_subject(&aud, &body, "deepseek-v4.1-flash", "flash", "default", &bob_sub);
    let r4 = send_http(
        addr,
        "POST",
        "/v1/chat/completions",
        &[(PROOF_HEADER, &p4), ("X-Flare-Owner", &alice_sub)],
        Some(&body),
    )
    .await;
    assert_eq!(r4.status, 200, "{}", String::from_utf8_lossy(&r4.body));
    assert_eq!(
        cached_of(&r4),
        0,
        "cross-subject signed QoS request must not hit another tenant's cache even with spoofed X-Flare-Owner"
    );

    serving.abort();
    let _ = runtime.close();
}

#[tokio::test]
async fn qos_models_endpoint_filters_strictly_to_verifier_targets() {
    let signer = TestSigner::new();
    // Verifier permits ONLY `deepseek-v4.1-flash`, NOT `DeepSeek-V4.1-Flash-1214-Uncensored`
    // and NOT any dynamically registered LoRA alias.
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024));
    let fixture = spawn_fixture(FixtureOptions {
        aliases: true,
        api_key: Some("serving-secret".into()),
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;

    // Simulate a dynamic LoRA alias registered at runtime via /admin/loras.
    let dynamic_alias =
        parse_model_alias("dynamic-lora-alias=steering_scale=0.5").unwrap();
    let resolved_dyn =
        validate_and_resolve_aliases(&fixture.runtime.config().contract, &[dynamic_alias]).unwrap();
    fixture
        .state
        .aliases
        .write()
        .unwrap()
        .upsert_dynamic_aliases(resolved_dyn)
        .unwrap();

    // Unfiltered alias registry has 3 models; Managed QoS /v1/models must expose ONLY the 1 target.
    assert_eq!(fixture.state.aliases.read().unwrap().aliases().len(), 3);
    let resp = send_http(
        fixture.addr,
        "GET",
        "/v1/models",
        &[("Authorization", "Bearer serving-secret")],
        None,
    )
    .await;
    assert_eq!(resp.status, 200, "{}", String::from_utf8_lossy(&resp.body));
    let ids: Vec<String> = resp.json()["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|card| card["id"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(ids, vec!["deepseek-v4.1-flash".to_owned()]);
}

#[tokio::test]
async fn qos_separated_admin_bind_serves_admin_only_blocks_chat_and_asserts_port_collision() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let (_dir, bootstrap, manifest) = build_bootstrap_pair(false);
    let frontend = Arc::new(bootstrap.frontend);
    let capabilities = Arc::new(
        CoreCapabilities::from_contract(&bootstrap.model.contract, &manifest).unwrap(),
    );
    let grammar = Arc::new(
        crate::grammar::GrammarCompiler::new(
            frontend.tokenizer(),
            bootstrap.model.contract.vocabulary,
            &bootstrap.model.eos_token_ids,
            &[],
        )
        .unwrap(),
    );
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let decode_gate = Arc::new(AtomicBool::new(true));
    let runtime = Arc::new(
        ModelRuntime::start_with_executor(
            manifest,
            bootstrap.model,
            16,
            64,
            frontend.clone(),
            PolicyConfig::default(),
            DiffusionPolicyConfig::default(),
            move |exec_manifest| Ok(MockTextExecutor::new(exec_manifest, recorded, decode_gate)),
        )
        .unwrap(),
    );
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let aliases = ModelAliases::empty_for_test(runtime.config(), capabilities.clone(), &served_names);
    let state = Arc::new(HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: ServingRuntime::Text {
            model: runtime.clone(),
            grammar: Some(grammar),
        },
        capabilities,
        frontend,
        images: None,
        frontend_slots: Arc::new(Semaphore::new(2)),
        ingress_slots: Arc::new(Semaphore::new(8)),
        websockets: Arc::default(),
        control_slots: Arc::new(Semaphore::new(16)),
        telemetry_slots: Arc::new(Semaphore::new(16)),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 2,
        ingress_capacity: 8,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: Some("serving-secret".into()),
        allowed_origins: Vec::new(),
        admin_api_key: Some("admin-secret".into()),
        allow_unauthenticated_admin: false,
        owner_header: None,
        enable_grpc_continuations: false,
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
        served_names: served_names.clone(),
        thinking_token_budget: None,
        thinking_loop_guard: crate::server::ThinkingLoopGuardMode::Off,
        alias_thinking_loop_guards: std::collections::BTreeMap::new(),
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model: "deepseek-v4.1-flash".into(),
        aliases,
        overlays: crate::server::overlays::OverlayManager::empty(),
        observatory: crate::server::observatory::ObservatoryState::empty(),
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: Default::default(),
        shutdown_tx: watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        traces: Arc::new(crate::server::traces::TraceStore::default()),
        streams: Arc::new(crate::stream::StreamManager::default()),
        qos: Some(ManagedQos::for_test(&verifier, UploadLimiter::new(1024 * 1024))),
    });

    let main_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let main_addr = main_tcp.local_addr().unwrap();
    let admin_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin_addr = admin_tcp.local_addr().unwrap();

    // Post-bind port check passes for distinct ephemeral ports and rejects colliding ports
    // (including across distinct loopback IPs 127.0.0.1:<p> vs 127.0.0.2:<p>).
    validate_post_bind_admin_port(main_addr, admin_addr).unwrap();
    let colliding_admin: SocketAddr = format!("127.0.0.2:{}", main_addr.port()).parse().unwrap();
    let err = validate_post_bind_admin_port(main_addr, colliding_admin)
        .unwrap_err()
        .to_string();
    assert!(err.contains("must not share port"), "{err}");
    assert!(validate_post_bind_admin_port(main_addr, main_addr).is_err());

    let main_listener = crate::server::listener::HttpListener::with_limits(main_tcp, false, 64);
    let admin_listener = crate::server::listener::HttpListener::with_limits(admin_tcp, false, 64);
    let main_app = router(state.clone(), &served_names, 1024 * 1024)
        .layer(axum::Extension(crate::server::AdminListenerEnabled(false)));
    let admin_app = admin_only_router(state.clone())
        .layer(axum::Extension(crate::server::AdminListenerEnabled(true)));

    let main_task = tokio::spawn(async move {
        let _ = crate::server::listener::serve_http(main_listener, main_app, std::future::pending())
            .await;
    });
    let admin_task = tokio::spawn(async move {
        let _ = crate::server::listener::serve_http(admin_listener, admin_app, std::future::pending())
            .await;
    });

    // 1. Separated admin port MUST NOT mount /v1/chat/completions or /v1/models (404).
    let chat_body = br#"{"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let aud = send_http(main_addr, "GET", "/health", &[], None)
        .await
        .header(AUDIENCE_HEADER)
        .unwrap()
        .to_owned();
    let proof = signer.sign(&aud, chat_body, "deepseek-v4.1-flash", "flash", "default");
    for extra in [
        vec![("Authorization", "Bearer admin-secret")],
        vec![
            ("Authorization", "Bearer serving-secret"),
            (PROOF_HEADER, proof.as_str()),
        ],
    ] {
        let resp = send_http(
            admin_addr,
            "POST",
            "/v1/chat/completions",
            &extra,
            Some(chat_body),
        )
        .await;
        assert_eq!(
            resp.status, 404,
            "separated admin port must reject /v1/chat/completions with 404"
        );
    }
    assert_eq!(
        send_http(
            admin_addr,
            "GET",
            "/v1/models",
            &[("Authorization", "Bearer admin-secret")],
            None
        )
        .await
        .status,
        404
    );

    // 2. Separated admin port enforces admin_api_key (rejects missing, serving key, and duplicate Authorization).
    assert_eq!(
        send_http(admin_addr, "GET", "/admin/loras", &[], None)
            .await
            .status,
        401
    );
    assert_eq!(
        send_http(
            admin_addr,
            "GET",
            "/admin/loras",
            &[("Authorization", "Bearer serving-secret")],
            None
        )
        .await
        .status,
        401
    );
    assert_eq!(
        send_http(
            admin_addr,
            "GET",
            "/admin/loras",
            &[
                ("Authorization", "Bearer admin-secret"),
                ("Authorization", "Bearer admin-secret"),
            ],
            None
        )
        .await
        .status,
        401
    );
    assert_eq!(
        send_http(
            admin_addr,
            "GET",
            "/admin/loras",
            &[("Authorization", "Bearer admin-secret")],
            None
        )
        .await
        .status,
        200
    );
    assert_eq!(
        send_http(admin_addr, "GET", "/v1/sleep", &[], None)
            .await
            .status,
        401
    );
    assert_eq!(
        send_http(
            admin_addr,
            "GET",
            "/v1/sleep",
            &[("Authorization", "Bearer admin-secret")],
            None
        )
        .await
        .status,
        200
    );
    assert_eq!(
        send_http(admin_addr, "GET", "/health", &[], None)
            .await
            .status,
        200
    );
    assert_eq!(
        send_http(admin_addr, "GET", "/metrics", &[], None)
            .await
            .status,
        200
    );

    // 3. Main QoS port still rejects /admin/loras and /v1/sleep with 404 while serving signed chat!
    assert_eq!(
        send_http(
            main_addr,
            "GET",
            "/admin/loras",
            &[("Authorization", "Bearer admin-secret")],
            None
        )
        .await
        .status,
        404
    );
    let ok_chat = send_http(
        main_addr,
        "POST",
        "/v1/chat/completions",
        &[
            ("Authorization", "Bearer serving-secret"),
            (PROOF_HEADER, proof.as_str()),
        ],
        Some(chat_body),
    )
    .await;
    assert_eq!(ok_chat.status, 200, "{}", String::from_utf8_lossy(&ok_chat.body));

    main_task.abort();
    admin_task.abort();
    let _ = runtime.close();
}

#[test]
fn qos_startup_accepts_lora_overlay_aliases_and_dual_ephemeral_binds() {
    let (_dir, bootstrap, manifest) = build_bootstrap_pair(true);
    let model = bootstrap.model;
    let capabilities = CoreCapabilities::from_contract(&model.contract, &manifest).unwrap();
    let signer = TestSigner::new();
    let served_names = vec!["deepseek-v4.1-flash".to_owned()];
    let mut cfg = ServerConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        admin_bind: Some("127.0.0.1:0".parse().unwrap()),
        admin_api_key: Some("admin-secret".into()),
        served_names: served_names.clone(),
        ..Default::default()
    };

    // 1. Dual `:0` ephemeral binds do NOT collide pre-bind (even across canonical IPv4-mapped IPv6),
    //    while non-zero canonical collisions and post-bind same-port collisions still fail closed.
    assert!(!same_canonical_socket(
        "127.0.0.1:0".parse().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
    ));
    assert!(!same_canonical_socket(
        "[::ffff:127.0.0.1]:0".parse().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
    ));
    assert!(same_canonical_socket(
        "[::ffff:127.0.0.1]:8000".parse().unwrap(),
        "127.0.0.1:8000".parse().unwrap(),
    ));
    assert!(validate_post_bind_admin_port(
        "127.0.0.1:41000".parse().unwrap(),
        "127.0.0.2:41000".parse().unwrap(),
    )
    .is_err());

    let dynamic_overlay_alias = crate::server::ModelAlias {
        name: "examreflex-lora".to_owned(),
        core_parameters: Default::default(),
        locked_keys: Default::default(),
        allowed_core_parameters: Default::default(),
    };

    // 2. WITHOUT static `--model-alias` (`!aliases.is_configured()`):
    //    - `validate_startup_pre_runtime` passes before `load_startup_overlays` runs.
    //    - `ManagedQos::from_config` rejects the overlay target before overlay registration,
    //      then succeeds once `upsert_dynamic_aliases` publishes `"examreflex-lora"`.
    let verifier_unconfigured = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("examreflex-lora", "examreflex"),
        ],
        1,
    );
    validate_startup_pre_runtime(&verifier_unconfigured, &cfg, &model, &capabilities).unwrap();
    cfg.bind = "[::ffff:127.0.0.1]:0".parse().unwrap();
    validate_startup_pre_runtime(&verifier_unconfigured, &cfg, &model, &capabilities).unwrap();
    cfg.bind = "127.0.0.1:0".parse().unwrap();

    let mut unconfigured_aliases = ModelAliases::new(
        model.clone(),
        Arc::new(capabilities.clone()),
        served_names.clone(),
        Vec::new(),
        None,
    );
    assert!(!unconfigured_aliases.is_configured());
    let err_before = ManagedQos::from_config(
        &verifier_unconfigured,
        &cfg,
        &model,
        &capabilities,
        &unconfigured_aliases,
    )
    .unwrap_err()
    .to_string();
    assert!(err_before.contains("examreflex-lora"), "{err_before}");

    unconfigured_aliases
        .upsert_dynamic_aliases(vec![dynamic_overlay_alias.clone()])
        .unwrap();
    assert!(!unconfigured_aliases.is_configured());
    let qos_unconfigured = ManagedQos::from_config(
        &verifier_unconfigured,
        &cfg,
        &model,
        &capabilities,
        &unconfigured_aliases,
    )
    .expect("startup --lora-overlay alias must be accepted without static --model-alias");
    assert!(qos_unconfigured.allowed_targets().contains("examreflex-lora"));
    assert!(
        qos_unconfigured
            .allowed_targets()
            .contains("deepseek-v4.1-flash")
    );

    let unknown_verifier = signer.verifier_config(&[("unlisted-overlay", "x")], 1);
    assert!(
        ManagedQos::from_config(
            &unknown_verifier,
            &cfg,
            &model,
            &capabilities,
            &unconfigured_aliases,
        )
        .is_err()
    );

    // 3. WITH static `--model-alias` (`aliases.is_configured() == true`):
    //    - `validate_startup_pre_runtime` passes before `load_startup_overlays`.
    //    - `ManagedQos::from_config` accepts both static and `--lora-overlay` aliases once loaded,
    //      while still rejecting bare `model_id` (`"org/ds41"`) and unlisted aliases.
    let verifier_configured = signer.verifier_config(
        &[
            ("deepseek-v4.1-flash", "flash"),
            ("DeepSeek-V4.1-Flash-1214-Uncensored", "flash-warmind"),
            ("examreflex-lora", "examreflex"),
        ],
        1,
    );
    validate_startup_pre_runtime(&verifier_configured, &cfg, &model, &capabilities).unwrap();
    let mut configured_aliases =
        build_test_aliases(&model, Arc::new(capabilities.clone()), &served_names);
    assert!(configured_aliases.is_configured());
    assert!(
        ManagedQos::from_config(
            &verifier_configured,
            &cfg,
            &model,
            &capabilities,
            &configured_aliases,
        )
        .is_err()
    );
    configured_aliases
        .upsert_dynamic_aliases(vec![dynamic_overlay_alias])
        .unwrap();
    let qos_configured = ManagedQos::from_config(
        &verifier_configured,
        &cfg,
        &model,
        &capabilities,
        &configured_aliases,
    )
    .expect("startup --lora-overlay alias must be accepted alongside static --model-alias");
    assert!(qos_configured.allowed_targets().contains("examreflex-lora"));

    let bare_id_verifier = signer.verifier_config(&[("org/ds41", "flash")], 1);
    assert!(
        ManagedQos::from_config(
            &bare_id_verifier,
            &cfg,
            &model,
            &capabilities,
            &configured_aliases,
        )
        .is_err()
    );
}

#[tokio::test]
async fn stream_resume_clears_feeding_before_response_and_allows_back_to_back_resume() {
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: Some("stream-lease-test-key".into()),
        managed: None,
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;
    let auth = [
        ("Authorization", "Bearer stream-lease-test-key"),
        ("Content-Type", "application/json"),
    ];

    let create_body = br#"{"stream_id":"lease-check","system_prompt":"You are concise."}"#;
    let created = send_http(fixture.addr, "POST", "/v1/streams", &auth, Some(create_body)).await;
    assert_eq!(created.status, 201, "{}", String::from_utf8_lossy(&created.body));

    let input_body = br#"{"role":"user","text":"hello absorb","delivery":"now"}"#;
    let posted = send_http(
        fixture.addr,
        "POST",
        "/v1/streams/lease-check/inputs",
        &auth,
        Some(input_body),
    )
    .await;
    assert_eq!(posted.status, 200, "{}", String::from_utf8_lossy(&posted.body));

    // 1. absorb: true resume must report unfed.feeding == 0 and unfed.queued == 0 in its own response.
    let absorb_body = br#"{"max_tokens":0,"absorb":true}"#;
    let absorbed = send_http(
        fixture.addr,
        "POST",
        "/v1/streams/lease-check/resume",
        &auth,
        Some(absorb_body),
    )
    .await;
    assert_eq!(absorbed.status, 200, "{}", String::from_utf8_lossy(&absorbed.body));
    let absorbed_json = absorbed.json();
    assert_eq!(absorbed_json["stop_reason"], "absorbed", "{absorbed_json}");
    assert_eq!(absorbed_json["unfed"]["feeding"], 0, "{absorbed_json}");
    assert_eq!(absorbed_json["unfed"]["inbox"], 0, "{absorbed_json}");
    assert_eq!(absorbed_json["unfed"]["held_tools"], 0, "{absorbed_json}");
    assert_eq!(absorbed_json["unfed"]["parked_images"], 0, "{absorbed_json}");
    assert_eq!(absorbed_json["unfed"]["prefill_fences"], 0, "{absorbed_json}");

    // 2. Back-to-back normal resume must succeed (no 409 Conflict) and also report unfed.feeding == 0.
    let normal_body = br#"{"max_tokens":2,"absorb":false}"#;
    let resumed_1 = send_http(
        fixture.addr,
        "POST",
        "/v1/streams/lease-check/resume",
        &auth,
        Some(normal_body),
    )
    .await;
    assert_eq!(resumed_1.status, 200, "{}", String::from_utf8_lossy(&resumed_1.body));
    let r1_json = resumed_1.json();
    assert_eq!(r1_json["unfed"]["feeding"], 0, "{r1_json}");
    assert_eq!(r1_json["unfed"]["inbox"], 0, "{r1_json}");
    assert_eq!(r1_json["unfed"]["held_tools"], 0, "{r1_json}");
    assert_eq!(r1_json["unfed"]["parked_images"], 0, "{r1_json}");
    assert_eq!(r1_json["unfed"]["prefill_fences"], 0, "{r1_json}");

    let resumed_2 = send_http(
        fixture.addr,
        "POST",
        "/v1/streams/lease-check/resume",
        &auth,
        Some(normal_body),
    )
    .await;
    assert_eq!(resumed_2.status, 200, "{}", String::from_utf8_lossy(&resumed_2.body));
    let r2_json = resumed_2.json();
    assert_eq!(r2_json["unfed"]["feeding"], 0, "{r2_json}");
    assert_eq!(r2_json["unfed"]["inbox"], 0, "{r2_json}");
    assert_eq!(r2_json["unfed"]["held_tools"], 0, "{r2_json}");
    assert_eq!(r2_json["unfed"]["parked_images"], 0, "{r2_json}");
    assert_eq!(r2_json["unfed"]["prefill_fences"], 0, "{r2_json}");

    fixture.serving.abort();
}

#[tokio::test]
async fn qos_managed_stream_control_routes_require_signed_proof() {
    let signer = TestSigner::new();
    let verifier = signer.verifier_config(&[("deepseek-v4.1-flash", "flash")], 1);
    let managed = ManagedQos {
        gate: Arc::new(Gate::new(&verifier).unwrap()),
        vip_slots: 1,
        allowed_targets: Arc::new(verifier.targets().keys().cloned().collect()),
        uploads: UploadLimiter::new(1024 * 1024),
        before_blocking_verify: None,
    };
    let fixture = spawn_fixture(FixtureOptions {
        aliases: false,
        api_key: None,
        managed: Some(managed),
        max_body_bytes: 1024 * 1024,
        wake_on_request: false,
        sleep_controller: None,
    })
    .await;

    for (method, path, body) in [
        ("GET", "/v1/streams", None),
        (
            "POST",
            "/v1/streams/s1/inputs",
            Some(&br#"{"role":"user","text":"hi","delivery":"now"}"#[..]),
        ),
        (
            "POST",
            "/v1/streams/s1/sampling",
            Some(&br#"{"channel":0,"temperature":0.5}"#[..]),
        ),
        (
            "POST",
            "/v1/streams/s1/checkpoints",
            Some(&br#"{"checkpoint_id":"cp1"}"#[..]),
        ),
    ] {
        let headers = if body.is_some() {
            &[("Content-Type", "application/json")][..]
        } else {
            &[][..]
        };
        let resp = send_http(fixture.addr, method, path, headers, body).await;
        let text = String::from_utf8_lossy(&resp.body);
        assert_eq!(resp.status, 403, "{method} {path} -> {} {text}", resp.status);
        assert!(
            text.contains("missing X-Inference-QoS header"),
            "{method} {path} -> {text}"
        );
    }

    fixture.serving.abort();
}
