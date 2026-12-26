/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::HashSet,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use ring::{
    digest::{SHA256, digest},
    signature::{Ed25519KeyPair, KeyPair},
};

use super::*;

const TEST_SEED_PRIMARY: [u8; 32] = [0x42; 32];
const TEST_SEED_SECONDARY: [u8; 32] = [0x24; 32];
const BASE_BODY: &[u8] =
    br#"{"model":"stock","messages":[{"role":"user","content":"hello"}],"stream":true,"service_tier":"priority"}"#;

struct FakeClock {
    wall: Mutex<Option<Duration>>,
    mono: Mutex<Instant>,
}

impl FakeClock {
    fn new(wall: Option<Duration>, mono: Instant) -> Arc<Self> {
        Arc::new(Self {
            wall: Mutex::new(wall),
            mono: Mutex::new(mono),
        })
    }

    fn set_wall(&self, wall: Option<Duration>) {
        *self.wall.lock().unwrap() = wall;
    }

    fn advance_mono(&self, delta: Duration) {
        let mut mono = self.mono.lock().unwrap();
        *mono += delta;
    }
}

impl Clock for FakeClock {
    fn wall_now(&self) -> Option<Duration> {
        *self.wall.lock().unwrap()
    }

    fn mono_now(&self) -> Instant {
        *self.mono.lock().unwrap()
    }
}

fn synthetic_keypair(seed: &[u8; 32]) -> Ed25519KeyPair {
    Ed25519KeyPair::from_seed_unchecked(seed).expect("deterministic test Ed25519 seed")
}

fn sha256_hex(bytes: &[u8]) -> String {
    encode_hex_lower(digest(&SHA256, bytes).as_ref())
}

fn public_key_b64(keypair: &Ed25519KeyPair) -> String {
    URL_SAFE_NO_PAD.encode(keypair.public_key().as_ref())
}

fn config_bytes(keypair: &Ed25519KeyPair, targets_json: &str, vip_slots: usize) -> Vec<u8> {
    format!(
        r#"{{"v":1,"public_key":"{}","targets":{},"vip_slots":{}}}"#,
        public_key_b64(keypair),
        targets_json,
        vip_slots,
    )
    .into_bytes()
}

fn test_config(keypair: &Ed25519KeyPair) -> VerifierConfig {
    let raw = config_bytes(keypair, r#"{"stock":"flash","alt":"warm"}"#, 1);
    let pin = sha256_hex(&raw);
    VerifierConfig::from_bytes(&raw, &pin).expect("valid synthetic verifier config")
}

fn sign_raw_claim(keypair: &Ed25519KeyPair, claim_json: &[u8], body: &[u8]) -> Vec<u8> {
    let payload_b64 = URL_SAFE_NO_PAD.encode(claim_json);
    let body_hash = sha256_hex(body);
    let message = format!(
        "inference-qos-v1\nPOST\n/v1/chat/completions\n{body_hash}\n{payload_b64}"
    );
    let signature = keypair.sign(message.as_bytes());
    let sig_b64 = URL_SAFE_NO_PAD.encode(signature.as_ref());
    format!("{payload_b64}.{sig_b64}").into_bytes()
}

struct ClaimBuilder {
    aud: String,
    nonce: String,
    iat: u64,
    exp: u64,
    subject: String,
    model: String,
    target: String,
    revision: u64,
    lane: String,
    batch_wait_s: u64,
    max_concurrent: String,
    rolling_5h: String,
    monthly: String,
}

impl ClaimBuilder {
    fn new(aud: &str, serial: u64) -> Self {
        Self {
            aud: aud.to_owned(),
            nonce: format!("{serial:032x}"),
            iat: 990,
            exp: 1020,
            subject: "a".repeat(32),
            model: "flash".to_owned(),
            target: "stock".to_owned(),
            revision: 7,
            lane: "vip".to_owned(),
            batch_wait_s: 0,
            max_concurrent: "2".to_owned(),
            rolling_5h: "null".to_owned(),
            monthly: "null".to_owned(),
        }
    }

    fn to_json(&self) -> Vec<u8> {
        format!(
            concat!(
                r#"{{"v":1,"aud":"{}","nonce":"{}","iat":{},"exp":{},"#,
                r#""subject":"{}","model":"{}","target":"{}","revision":{},"#,
                r#""lane":"{}","batch_wait_s":{},"max_concurrent":{},"#,
                r#""rolling_5h":{},"monthly":{}}}"#,
            ),
            self.aud,
            self.nonce,
            self.iat,
            self.exp,
            self.subject,
            self.model,
            self.target,
            self.revision,
            self.lane,
            self.batch_wait_s,
            self.max_concurrent,
            self.rolling_5h,
            self.monthly,
        )
        .into_bytes()
    }

    fn sign(&self, keypair: &Ed25519KeyPair, body: &[u8]) -> Vec<u8> {
        sign_raw_claim(keypair, &self.to_json(), body)
    }
}

fn gate_with_fake_clock(
    config: &VerifierConfig,
    wall: Option<Duration>,
    replay_limit: usize,
) -> (Gate, Arc<FakeClock>, Instant) {
    let mono = Instant::now();
    let clock = FakeClock::new(wall, mono);
    let gate = Gate::with_clock_and_limit(config, clock.clone(), replay_limit)
        .expect("construct test gate");
    (gate, clock, mono)
}

#[test]
fn types_satisfy_thread_safety_and_redaction_contracts() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VerifierConfig>();
    assert_send_sync::<Gate>();
    assert_send_sync::<Denial>();

    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let pub_b64 = public_key_b64(&keypair);
    let pub_hex = encode_hex_lower(keypair.public_key().as_ref());
    let config = test_config(&keypair);
    let cloned = config.clone();
    assert_eq!(config, cloned);
    assert_eq!(config.vip_slots(), 1);
    assert_eq!(
        config.targets().get("stock").map(String::as_str),
        Some("flash")
    );
    assert_eq!(
        config.targets().get("alt").map(String::as_str),
        Some("warm")
    );

    let cfg_debug = format!("{config:?}");
    assert!(cfg_debug.contains("<redacted>"));
    assert!(!cfg_debug.contains(&pub_b64));
    assert!(!cfg_debug.contains(&pub_hex));

    let (gate, _clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), MAX_REPLAY_ENTRIES);
    let nonce_hex = "0123456789abcdef0123456789abcdef";
    let mut claim = ClaimBuilder::new(gate.audience(), 1);
    claim.nonce = nonce_hex.to_owned();
    let header = claim.sign(&keypair, BASE_BODY);
    assert!(gate.verify(&header, BASE_BODY).is_ok());

    let gate_debug = format!("{gate:?}");
    assert!(gate_debug.contains("<redacted>"));
    assert!(!gate_debug.contains(gate.audience()));
    assert!(!gate_debug.contains(&pub_b64));
    assert!(!gate_debug.contains(&pub_hex));
    assert!(!gate_debug.contains(nonce_hex));
}

#[test]
fn verifier_config_validates_digest_size_schema_and_strict_json() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let pub_b64 = public_key_b64(&keypair);

    // Valid configs: trailing newline, vip_slots bounds 0 and 65535, boundary alias lengths (1 and 128).
    let name_128 = format!("A{}", "b._:/-09".repeat(16))[..128].to_owned();
    let valid_raw = format!(
        "{{\"v\":1,\"public_key\":\"{pub_b64}\",\"targets\":{{\"a\":\"x\",\"{name_128}\":\"{name_128}\"}},\"vip_slots\":0}}\n"
    )
    .into_bytes();
    let valid = VerifierConfig::from_bytes(&valid_raw, &sha256_hex(&valid_raw))
        .expect("accept vip_slots=0, trailing newline, 1- and 128-char names");
    assert_eq!(valid.vip_slots(), 0);
    assert_eq!(valid.targets().len(), 2);

    let max_vip_raw = config_bytes(&keypair, r#"{"stock":"flash","alt":"flash"}"#, 65_535);
    let max_vip = VerifierConfig::from_bytes(&max_vip_raw, &sha256_hex(&max_vip_raw))
        .expect("accept vip_slots=65535 and shared canonical target");
    assert_eq!(max_vip.vip_slots(), 65_535);

    // Exact 64 KiB boundary accepted; 64 KiB + 1 byte rejected.
    let base_raw = config_bytes(&keypair, r#"{"stock":"flash"}"#, 1);
    let mut exact_64k = base_raw.clone();
    exact_64k.resize(MAX_VERIFIER_CONFIG_BYTES, b' ');
    assert!(VerifierConfig::from_bytes(&exact_64k, &sha256_hex(&exact_64k)).is_ok());

    let mut over_64k = base_raw.clone();
    over_64k.resize(MAX_VERIFIER_CONFIG_BYTES + 1, b' ');
    assert!(VerifierConfig::from_bytes(&over_64k, &sha256_hex(&over_64k)).is_err());

    // Empty bytes rejected.
    assert!(VerifierConfig::from_bytes(b"", &sha256_hex(b"")).is_err());

    // Digest checks: wrong digest, uppercase hex, trailing newline, 0x prefix, short/long.
    let good_pin = sha256_hex(&base_raw);
    let mut flipped_pin = good_pin.clone();
    flipped_pin.pop();
    flipped_pin.push(if good_pin.ends_with('0') { '1' } else { '0' });
    assert!(VerifierConfig::from_bytes(&base_raw, &flipped_pin).is_err());
    assert!(VerifierConfig::from_bytes(&base_raw, &good_pin.to_uppercase()).is_err());
    assert!(VerifierConfig::from_bytes(&base_raw, &format!("{good_pin}\n")).is_err());
    assert!(VerifierConfig::from_bytes(&base_raw, &format!("0x{good_pin}")).is_err());
    assert!(VerifierConfig::from_bytes(&base_raw, &good_pin[..63]).is_err());

    // Non-canonical trailing bits in 32-byte base64url public key (last char encodes 4 data bits + 2 pad bits).
    let mut non_canonical_key = pub_b64.as_bytes().to_vec();
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let last_idx = alphabet
        .iter()
        .position(|&c| c == *non_canonical_key.last().unwrap())
        .unwrap();
    *non_canonical_key.last_mut().unwrap() = alphabet[last_idx ^ 1];
    let non_canonical_key = String::from_utf8(non_canonical_key).unwrap();

    let standard_b64_slash = base64::engine::general_purpose::STANDARD_NO_PAD.encode([0xffu8; 32]);
    let standard_b64_plus = base64::engine::general_purpose::STANDARD_NO_PAD.encode([0xfbu8; 32]);
    let padded_key = format!("{pub_b64}=");
    let hex_key = encode_hex_lower(keypair.public_key().as_ref());
    let key_31 = URL_SAFE_NO_PAD.encode(&keypair.public_key().as_ref()[..31]);
    let mut raw_33 = [0u8; 33];
    raw_33[..32].copy_from_slice(keypair.public_key().as_ref());
    let key_33 = URL_SAFE_NO_PAD.encode(raw_33);
    let name_129 = "a".repeat(129);

    let invalid_configs = vec![
        format!(r#"{{"v":2,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1.0,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1e0,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":true,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":"1","public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}}}}"#),
        format!(
            r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1,"extra":0}}"#
        ),
        format!(
            r#"{{"v":1,"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#
        ),
        format!(
            r#"{{"v":1,"\u0076":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}}"#
        ),
        format!(
            r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f","s":"f"}},"vip_slots":1}}"#
        ),
        format!(
            r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f","\u0073":"f"}},"vip_slots":1}}"#
        ),
        format!(r#"{{"v":1,"public_key":"{padded_key}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(
            r#"{{"v":1,"public_key":"{standard_b64_slash}","targets":{{"s":"f"}},"vip_slots":1}}"#
        ),
        format!(
            r#"{{"v":1,"public_key":"{standard_b64_plus}","targets":{{"s":"f"}},"vip_slots":1}}"#
        ),
        format!(
            r#"{{"v":1,"public_key":"{non_canonical_key}","targets":{{"s":"f"}},"vip_slots":1}}"#
        ),
        format!(r#"{{"v":1,"public_key":"{hex_key}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{key_31}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{key_33}","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"","targets":{{"s":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"-bad":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"_bad"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"{name_129}":"f"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"bad name"}},"vip_slots":1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":-1}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":65536}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1.0}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1e0}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":true}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":null}}"#),
        format!(r#"{{"v":1,"public_key":"{pub_b64}","targets":{{"s":"f"}},"vip_slots":1}} {{}}"#),
        "[]".to_owned(),
    ];

    for bad in invalid_configs {
        let bytes = bad.as_bytes();
        let err = VerifierConfig::from_bytes(bytes, &sha256_hex(bytes))
            .expect_err(&format!("expected verifier config rejection for: {bad}"));
        assert!(
            !err.to_string().contains(&pub_b64),
            "config error message must not leak public_key"
        );
    }

    // Invalid UTF-8 rejected.
    let bad_utf8 = b"\xff\xfe\xfd";
    assert!(VerifierConfig::from_bytes(bad_utf8, &sha256_hex(bad_utf8)).is_err());
}

#[test]
fn real_system_clock_and_fresh_listener_audiences_work_end_to_end() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);

    let gate_a = Gate::new(&config).expect("gate A");
    let gate_b = Gate::new(&config).expect("gate B");
    assert_eq!(gate_a.audience().len(), 32);
    assert_eq!(gate_b.audience().len(), 32);
    assert!(decode_hex_lower::<16>(gate_a.audience().as_bytes()).is_some());
    assert!(is_valid_name(gate_a.audience()));
    assert_ne!(gate_a.audience(), gate_b.audience());

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mut claim = ClaimBuilder::new(gate_a.audience(), 1);
    claim.iat = now_secs;
    claim.exp = now_secs + 30;
    let header = claim.sign(&keypair, BASE_BODY);

    // Restarted listener with same verifier config rejects proof minted for gate A without inserting it.
    assert_eq!(gate_b.verify(&header, BASE_BODY), Err(Denial::Forbidden));
    assert!(gate_b.replay.lock().unwrap().used.is_empty());

    // Original listener accepts once, then rejects replay.
    let grant = gate_a.verify(&header, BASE_BODY).expect("real-clock grant");
    assert_eq!(grant.audience.as_ref(), gate_a.audience());
    assert_eq!(grant.lane, Lane::Vip);
    assert_eq!(gate_a.verify(&header, BASE_BODY), Err(Denial::Forbidden));

    // Concurrent Gate::new calls produce unique audiences.
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let cfg = config.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            Gate::new(&cfg).unwrap().audience().to_owned()
        }));
    }
    let audiences: HashSet<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(audiences.len(), 8);

    // Pre-epoch boot wall clock fails Gate construction closed.
    let pre_epoch_clock = FakeClock::new(None, Instant::now());
    assert!(Gate::with_clock_and_limit(&config, pre_epoch_clock, MAX_REPLAY_ENTRIES).is_err());
}

#[test]
fn positive_grants_cover_lanes_nullables_boundaries_aliases_and_vision_body() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);

    // Alias mapping: two engine aliases -> same canonical product, plus one distinct product.
    let raw = config_bytes(
        &keypair,
        r#"{"deepseek-v4.1-flash":"flash","flash-alias":"flash","DeepSeek-V4.1-Flash-1017-Uncensored":"flash-warmind"}"#,
        1,
    );
    let config = VerifierConfig::from_bytes(&raw, &sha256_hex(&raw)).unwrap();
    let boot_wall = Duration::from_secs(1000) + Duration::from_millis(250);
    let (gate, _clock, boot_mono) = gate_with_fake_clock(&config, Some(boot_wall), 64);

    // 1. All nullable fields null, Default lane, revision 0, exact n=1, use_beam_search=false,
    //    nested template kwargs with forbidden key name, and inline image data URL.
    let image_payload = "A".repeat(32 * 1024);
    let rich_body = format!(
        concat!(
            r#"{{"model":"deepseek-v4.1-flash","n":1,"use_beam_search":false,"service_tier":"priority","#,
            r#""chat_template_kwargs":{{"priority":"not a control","qos":"ignored"}},"#,
            r#""messages":[{{"role":"user","content":[{{"type":"text","text":"priority qos overlay_slot"}},"#,
            r#"{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}"}}}}]}}]}}"#,
        ),
        image_payload
    )
    .into_bytes();

    // Top-level core_parameters is unconditionally forbidden before nonce commit.
    let core_params_body = br#"{"model":"deepseek-v4.1-flash","core_parameters":{"steering_scale":1.0},"messages":[]}"#;
    let mut bad_cp = ClaimBuilder::new(gate.audience(), 1);
    bad_cp.target = "deepseek-v4.1-flash".to_owned();
    bad_cp.model = "flash".to_owned();
    assert_eq!(
        gate.verify(&bad_cp.sign(&keypair, core_params_body), core_params_body),
        Err(Denial::BadRequest)
    );

    let mut claim1 = ClaimBuilder::new(gate.audience(), 1);
    claim1.target = "deepseek-v4.1-flash".to_owned();
    claim1.model = "flash".to_owned();
    claim1.lane = "default".to_owned();
    claim1.revision = 0;
    claim1.batch_wait_s = 0;
    claim1.max_concurrent = "null".to_owned();
    claim1.rolling_5h = "null".to_owned();
    claim1.monthly = "null".to_owned();
    let grant1 = gate
        .verify(&claim1.sign(&keypair, &rich_body), &rich_body)
        .expect("default grant with null fields and vision payload");
    assert_eq!(grant1.scope.subject, [0xaa; 16]);
    assert_eq!(grant1.scope.model.as_ref(), "flash");
    assert_eq!(grant1.revision, 0);
    assert_eq!(grant1.lane, Lane::Default);
    assert_eq!(grant1.batch_wait, Duration::ZERO);
    assert_eq!(grant1.max_concurrent, None);
    assert_eq!(grant1.rolling, None);
    assert_eq!(grant1.monthly, None);
    assert_eq!(grant1.nonce, 1u128.to_be_bytes());

    // 2. Second alias mapped to the SAME canonical product shares identical Scope.
    let alias_body = br#"{"model":"flash-alias","messages":[]}"#;
    let mut claim2 = ClaimBuilder::new(gate.audience(), 2);
    claim2.target = "flash-alias".to_owned();
    claim2.model = "flash".to_owned();
    claim2.lane = "batch".to_owned();
    claim2.batch_wait_s = 86_400;
    claim2.revision = MAX_REVISION;
    claim2.max_concurrent = "65535".to_owned();
    claim2.rolling_5h = format!(r#"{{"tps":1000000,"until":{}}}"#, 990 + 18_001);
    claim2.monthly = format!(r#"{{"tps":1,"until":{}}}"#, 990 + 31 * 86_400);
    let grant2 = gate
        .verify(&claim2.sign(&keypair, alias_body), alias_body)
        .expect("batch grant at upper bounds");
    assert_eq!(grant2.scope, grant1.scope);
    assert_eq!(grant2.revision, MAX_REVISION);
    assert_eq!(grant2.lane, Lane::Batch);
    assert_eq!(grant2.batch_wait, Duration::from_secs(86_400));
    assert_eq!(grant2.max_concurrent, Some(65_535));
    let expected_rolling_until =
        boot_mono + (Duration::from_secs(990 + 18_001) - boot_wall);
    let expected_monthly_until =
        boot_mono + (Duration::from_secs(990 + 31 * 86_400) - boot_wall);
    assert_eq!(
        grant2.rolling,
        Some(Window {
            tps: 1_000_000,
            until: expected_rolling_until,
        })
    );
    assert_eq!(
        grant2.monthly,
        Some(Window {
            tps: 1,
            until: expected_monthly_until,
        })
    );

    // 3. Distinct canonical product produces a distinct Scope even with identical subject,
    //    and preserves independent window intervals when monthly expires before rolling.
    let warmind_body = br#"{"model":"DeepSeek-V4.1-Flash-1017-Uncensored","messages":[]}"#;
    let mut claim3 = ClaimBuilder::new(gate.audience(), 3);
    claim3.target = "DeepSeek-V4.1-Flash-1017-Uncensored".to_owned();
    claim3.model = "flash-warmind".to_owned();
    claim3.lane = "batch".to_owned();
    claim3.batch_wait_s = 0;
    claim3.max_concurrent = "1".to_owned();
    claim3.rolling_5h = r#"{"tps":25,"until":1600}"#.to_owned();
    claim3.monthly = r#"{"tps":8,"until":1300}"#.to_owned();
    let grant3 = gate
        .verify(&claim3.sign(&keypair, warmind_body), warmind_body)
        .expect("distinct canonical product grant");
    assert_ne!(grant3.scope, grant1.scope);
    assert_eq!(grant3.scope.model.as_ref(), "flash-warmind");
    assert_eq!(grant3.max_concurrent, Some(1));
    let rolling3 = grant3.rolling.expect("rolling window present");
    let monthly3 = grant3.monthly.expect("monthly window present");
    assert_eq!(rolling3.tps, 25);
    assert_eq!(monthly3.tps, 8);
    assert_eq!(
        rolling3.until.duration_since(monthly3.until),
        Duration::from_secs(300)
    );

    // 4. Already-expired pre-boot window (until == iat + 1 < boot_wall) converts cleanly.
    let mut claim4 = ClaimBuilder::new(gate.audience(), 4);
    claim4.target = "DeepSeek-V4.1-Flash-1017-Uncensored".to_owned();
    claim4.model = "flash-warmind".to_owned();
    claim4.rolling_5h = r#"{"tps":7,"until":991}"#.to_owned();
    let grant4 = gate
        .verify(&claim4.sign(&keypair, warmind_body), warmind_body)
        .expect("pre-boot expired window grant");
    if let Some(window) = grant4.rolling {
        assert_eq!(window.tps, 7);
        assert!(window.until < boot_mono);
    }
}

#[test]
fn required_nullable_fields_duplicates_floats_and_claim_bounds_are_enforced() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let (gate, _clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 64);
    let aud = gate.audience().to_owned();

    // Every single required claim key — including nullable max_concurrent, rolling_5h, monthly —
    // must fail when omitted.
    let base_fields: Vec<(&str, String)> = vec![
        ("v", "1".into()),
        ("aud", format!("\"{aud}\"")),
        ("nonce", format!("\"{:032x}\"", 10)),
        ("iat", "990".into()),
        ("exp", "1020".into()),
        ("subject", format!("\"{}\"", "a".repeat(32))),
        ("model", "\"flash\"".into()),
        ("target", "\"stock\"".into()),
        ("revision", "1".into()),
        ("lane", "\"vip\"".into()),
        ("batch_wait_s", "0".into()),
        ("max_concurrent", "null".into()),
        ("rolling_5h", "null".into()),
        ("monthly", "null".into()),
    ];

    for omit_idx in 0..base_fields.len() {
        let omitted = base_fields[omit_idx].0;
        let json = format!(
            "{{{}}}",
            base_fields
                .iter()
                .enumerate()
                .filter(|(idx, _)| *idx != omit_idx)
                .map(|(_, (k, v))| format!("\"{k}\":{v}"))
                .collect::<Vec<_>>()
                .join(",")
        );
        let header = sign_raw_claim(&keypair, json.as_bytes(), BASE_BODY);
        assert_eq!(
            gate.verify(&header, BASE_BODY),
            Err(Denial::Forbidden),
            "omitting required claim key {omitted} must be rejected"
        );
    }

    // Mutated claims covering unknown keys, duplicate keys (literal & escaped), floats/exponents/bools,
    // range bounds, rounding carry distinction, and target/audience mismatches.
    let make_with_override = |serial: u64, key: &str, raw_val: &str| -> Vec<u8> {
        let mut fields = base_fields.clone();
        fields[2].1 = format!("\"{serial:032x}\"");
        if let Some((_, val)) = fields.iter_mut().find(|(k, _)| *k == key) {
            *val = raw_val.to_owned();
        } else {
            fields.push((key, raw_val.to_owned()));
        }
        format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(k, v)| format!("\"{k}\":{v}"))
                .collect::<Vec<_>>()
                .join(",")
        )
        .into_bytes()
    };

    let bad_overrides: Vec<(&str, String)> = vec![
        ("v", "2".into()),
        ("v", "1.0".into()),
        ("v", "1e0".into()),
        ("v", "true".into()),
        ("v", "\"1\"".into()),
        ("aud", "\"other-audience\"".into()),
        ("nonce", "\"not-hex\"".into()),
        ("nonce", format!("\"{}\"", "A".repeat(32))),
        ("nonce", format!("\"{}\"", "a".repeat(31))),
        ("subject", "\"client\"".into()),
        ("subject", format!("\"{}\"", "A".repeat(32))),
        ("iat", "1001".into()),
        ("iat", "990.0".into()),
        ("iat", "9.9e2".into()),
        ("iat", "-1".into()),
        ("iat", "-0".into()),
        ("exp", "1000".into()),
        ("exp", "990".into()),
        ("exp", "1051".into()),
        ("exp", "1020.0".into()),
        ("exp", "1020e0".into()),
        ("model", "\"warm\"".into()),
        ("model", "[\"flash\"]".into()),
        ("target", "\"unknown\"".into()),
        ("revision", "-1".into()),
        ("revision", (MAX_REVISION + 1).to_string()),
        ("revision", "1.0".into()),
        ("revision", "1e1".into()),
        ("revision", "false".into()),
        ("lane", "\"gold\"".into()),
        ("lane", "\"VIP\"".into()),
        ("batch_wait_s", "1".into()),
        ("batch_wait_s", "0.0".into()),
        ("batch_wait_s", "false".into()),
        ("max_concurrent", "0".into()),
        ("max_concurrent", "65536".into()),
        ("max_concurrent", "1.0".into()),
        ("max_concurrent", "1e0".into()),
        ("max_concurrent", "true".into()),
        ("max_concurrent", "\"1\"".into()),
        ("rolling_5h", r#"{"tps":0,"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1000001,"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1.0,"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1e1,"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1,"until":990}"#.into()),
        ("rolling_5h", format!(r#"{{"tps":1,"until":{}}}"#, 990 + 18_002)),
        ("rolling_5h", r#"{"tps":1,"until":1100.0}"#.into()),
        ("rolling_5h", r#"{"tps":1,"until":1100,"extra":1}"#.into()),
        ("rolling_5h", r#"{"tps":1}"#.into()),
        ("rolling_5h", r#"{"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1,"tps":1,"until":1100}"#.into()),
        ("rolling_5h", r#"{"tps":1,"\u0074ps":1,"until":1100}"#.into()),
        ("rolling_5h", "[]".into()),
        ("monthly", r#"{"tps":0,"until":1100}"#.into()),
        ("monthly", r#"{"tps":1,"until":990}"#.into()),
        ("monthly", format!(r#"{{"tps":1,"until":{}}}"#, 990 + 31 * 86_400 + 1)),
        ("monthly", r#"{"tps":1.5,"until":1100}"#.into()),
        ("monthly", r#"{"tps":1,"until":1100,"until":1100}"#.into()),
        ("unknown", "1".into()),
    ];

    for (idx, (key, val)) in bad_overrides.into_iter().enumerate() {
        let claim_bytes = make_with_override(100 + idx as u64, key, &val);
        let header = sign_raw_claim(&keypair, &claim_bytes, BASE_BODY);
        assert_eq!(
            gate.verify(&header, BASE_BODY),
            Err(Denial::Forbidden),
            "invalid override {key}={val} must be rejected"
        );
    }

    // Batch wait upper bound 86401 and default lane with non-zero batch_wait_s rejected.
    let mut batch_over = ClaimBuilder::new(&aud, 300);
    batch_over.lane = "batch".to_owned();
    batch_over.batch_wait_s = 86_401;
    assert_eq!(
        gate.verify(&batch_over.sign(&keypair, BASE_BODY), BASE_BODY),
        Err(Denial::Forbidden)
    );

    let mut default_wait = ClaimBuilder::new(&aud, 301);
    default_wait.lane = "default".to_owned();
    default_wait.batch_wait_s = 1;
    assert_eq!(
        gate.verify(&default_wait.sign(&keypair, BASE_BODY), BASE_BODY),
        Err(Denial::Forbidden)
    );

    // Duplicate top-level claim keys (literal and unicode-escaped) and trailing claim tokens.
    let valid_json = String::from_utf8(ClaimBuilder::new(&aud, 302).to_json()).unwrap();
    let dup_literal = format!("{},\"v\":1}}", &valid_json[..valid_json.len() - 1]);
    let dup_escaped = format!("{},\"\\u0076\":1}}", &valid_json[..valid_json.len() - 1]);
    let dup_nullable = format!(
        "{},\"max_concurrent\":null}}",
        &valid_json[..valid_json.len() - 1]
    );
    let trailing = format!("{valid_json} {{}}");
    for raw_claim in [dup_literal, dup_escaped, dup_nullable, trailing] {
        let header = sign_raw_claim(&keypair, raw_claim.as_bytes(), BASE_BODY);
        assert_eq!(gate.verify(&header, BASE_BODY), Err(Denial::Forbidden));
    }

    // Exact boundary positives: iat == now, exp == iat + 1, exp == iat + 60.
    let mut boundary_min = ClaimBuilder::new(&aud, 310);
    boundary_min.iat = 1000;
    boundary_min.exp = 1001;
    assert!(
        gate.verify(&boundary_min.sign(&keypair, BASE_BODY), BASE_BODY)
            .is_ok()
    );

    let mut boundary_max = ClaimBuilder::new(&aud, 311);
    boundary_max.iat = 1000;
    boundary_max.exp = 1060;
    assert!(
        gate.verify(&boundary_max.sign(&keypair, BASE_BODY), BASE_BODY)
            .is_ok()
    );
}

#[test]
fn cryptographic_and_wire_envelope_failures_return_forbidden() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let wrong_key = synthetic_keypair(&TEST_SEED_SECONDARY);
    let config = test_config(&keypair);
    let (gate, _clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 64);

    let claim = ClaimBuilder::new(gate.audience(), 1);
    let valid_header = claim.sign(&keypair, BASE_BODY);
    let dot = valid_header.iter().position(|&b| b == b'.').unwrap();
    let payload_b64 = &valid_header[..dot];
    let sig_b64 = &valid_header[dot + 1..];

    // Wrong signing key.
    let wrong_key_header = claim.sign(&wrong_key, BASE_BODY);
    assert_eq!(
        gate.verify(&wrong_key_header, BASE_BODY),
        Err(Denial::Forbidden)
    );

    // Tampered body (single trailing space changes SHA-256).
    let mut tampered_body = BASE_BODY.to_vec();
    tampered_body.push(b' ');
    assert_eq!(
        gate.verify(&valid_header, &tampered_body),
        Err(Denial::Forbidden)
    );

    // Wrong domain prefix, HTTP method, path, or trailing newline in signed bytes.
    let body_hash = sha256_hex(BASE_BODY);
    let payload_str = std::str::from_utf8(payload_b64).unwrap();
    for bad_msg in [
        format!("inference-qos-v2\nPOST\n/v1/chat/completions\n{body_hash}\n{payload_str}"),
        format!("inference-qos-v1\nGET\n/v1/chat/completions\n{body_hash}\n{payload_str}"),
        format!("inference-qos-v1\nPOST\n/v1/completions\n{body_hash}\n{payload_str}"),
        format!("inference-qos-v1\nPOST\n/v1/chat/completions\n{body_hash}\n{payload_str}\n"),
        format!(
            "inference-qos-v1\nPOST\n/v1/chat/completions\n{}\n{payload_str}",
            body_hash.to_uppercase()
        ),
    ] {
        let sig = URL_SAFE_NO_PAD.encode(keypair.sign(bad_msg.as_bytes()).as_ref());
        let bad_header = format!("{payload_str}.{sig}").into_bytes();
        assert_eq!(gate.verify(&bad_header, BASE_BODY), Err(Denial::Forbidden));
    }

    // Flipped bit inside signature.
    let mut raw_sig = URL_SAFE_NO_PAD.decode(sig_b64).unwrap();
    raw_sig[0] ^= 0x01;
    let bad_sig_header =
        format!("{payload_str}.{}", URL_SAFE_NO_PAD.encode(&raw_sig)).into_bytes();
    assert_eq!(
        gate.verify(&bad_sig_header, BASE_BODY),
        Err(Denial::Forbidden)
    );

    // Truncated (63-byte) and oversized (65-byte) signatures.
    let short_sig = format!("{payload_str}.{}", URL_SAFE_NO_PAD.encode(&raw_sig[..63])).into_bytes();
    let mut raw_sig_65 = raw_sig.clone();
    raw_sig_65.push(0);
    let long_sig = format!("{payload_str}.{}", URL_SAFE_NO_PAD.encode(&raw_sig_65)).into_bytes();
    assert_eq!(gate.verify(&short_sig, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&long_sig, BASE_BODY), Err(Denial::Forbidden));

    // Padded base64url, non-canonical trailing bits in signature, standard base64 chars, bad separators, whitespace.
    let mut padded = valid_header.clone();
    padded.push(b'=');
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut non_canon_sig = valid_header.clone();
    let last_sig_idx = alphabet
        .iter()
        .position(|&c| c == *non_canon_sig.last().unwrap())
        .unwrap();
    *non_canon_sig.last_mut().unwrap() = alphabet[last_sig_idx ^ 1];

    let mut leading_space = vec![b' '];
    leading_space.extend_from_slice(&valid_header);
    let mut trailing_space = valid_header.clone();
    trailing_space.push(b' ');
    let mut extra_dot = valid_header.clone();
    extra_dot.extend_from_slice(b".extra");

    for bad_header in [
        b"".as_slice(),
        b"nodot".as_slice(),
        b".onlysig".as_slice(),
        b"onlypayload.".as_slice(),
        b"a+b.c/d".as_slice(),
        padded.as_slice(),
        non_canon_sig.as_slice(),
        leading_space.as_slice(),
        trailing_space.as_slice(),
        extra_dot.as_slice(),
    ] {
        assert_eq!(gate.verify(bad_header, BASE_BODY), Err(Denial::Forbidden));
    }

    // Header size boundary: largest valid signed header <= 4096 bytes accepted;
    // smallest valid signed header > 4096 bytes (4097 bytes) rejected.
    let claim_json = claim.to_json();
    let max_payload_b64_len = MAX_HEADER_BYTES - 1 - 86; // '.' + 86-char Ed25519 signature
    let max_raw_claim_len = (max_payload_b64_len / 4) * 3;
    let mut padded_claim_ok = claim_json.clone();
    padded_claim_ok.resize(max_raw_claim_len, b' ');
    let header_at_limit = sign_raw_claim(&keypair, &padded_claim_ok, BASE_BODY);
    assert_eq!(header_at_limit.len(), MAX_HEADER_BYTES - 1);
    assert!(gate.verify(&header_at_limit, BASE_BODY).is_ok());

    let mut padded_claim_over = ClaimBuilder::new(gate.audience(), 2).to_json();
    padded_claim_over.resize(max_raw_claim_len + 1, b' ');
    let header_over_limit = sign_raw_claim(&keypair, &padded_claim_over, BASE_BODY);
    assert_eq!(header_over_limit.len(), MAX_HEADER_BYTES + 1);
    assert_eq!(
        gate.verify(&header_over_limit, BASE_BODY),
        Err(Denial::Forbidden)
    );

    let over_limit_header = vec![b'a'; MAX_HEADER_BYTES + 1];
    assert_eq!(
        gate.verify(&over_limit_header, BASE_BODY),
        Err(Denial::Forbidden)
    );
}

#[test]
fn replay_interleaving_and_saturation_never_evict_live_entries() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 3);
    let aud = gate.audience().to_owned();

    // Insert grants with out-of-order / interleaved expiries: 1050, 1010, 1030.
    let mut c_1050 = ClaimBuilder::new(&aud, 1);
    c_1050.iat = 995;
    c_1050.exp = 1050;
    let h_1050 = c_1050.sign(&keypair, BASE_BODY);

    let mut c_1010 = ClaimBuilder::new(&aud, 2);
    c_1010.iat = 995;
    c_1010.exp = 1010;
    let h_1010 = c_1010.sign(&keypair, BASE_BODY);

    let mut c_1030 = ClaimBuilder::new(&aud, 3);
    c_1030.iat = 995;
    c_1030.exp = 1030;
    let h_1030 = c_1030.sign(&keypair, BASE_BODY);

    assert!(gate.verify(&h_1050, BASE_BODY).is_ok());
    assert!(gate.verify(&h_1010, BASE_BODY).is_ok());
    assert!(gate.verify(&h_1030, BASE_BODY).is_ok());

    // Cache is saturated at 3/3 live entries.
    // Fresh grant fails closed with 503 Unavailable without evicting any live entry.
    let mut c_fresh = ClaimBuilder::new(&aud, 4);
    c_fresh.iat = 1000;
    c_fresh.exp = 1040;
    let h_fresh = c_fresh.sign(&keypair, BASE_BODY);
    assert_eq!(gate.verify(&h_fresh, BASE_BODY), Err(Denial::Unavailable));

    // Replaying any live entry while saturated still returns 403 Forbidden (never 503, never accepted).
    assert_eq!(gate.verify(&h_1050, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&h_1010, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&h_1030, BASE_BODY), Err(Denial::Forbidden));

    // Advance to 1010: only h_1010 expires and is pruned; h_1030 and h_1050 remain live.
    clock.set_wall(Some(Duration::from_secs(1010)));
    assert!(gate.verify(&h_fresh, BASE_BODY).is_ok());
    assert_eq!(gate.verify(&h_1010, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&h_1030, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&h_1050, BASE_BODY), Err(Denial::Forbidden));

    // Advance to 1030: h_1030 expires; h_fresh (1040) and h_1050 (1050) remain live.
    clock.set_wall(Some(Duration::from_secs(1030)));
    assert_eq!(gate.verify(&h_1050, BASE_BODY), Err(Denial::Forbidden));
    assert_eq!(gate.verify(&h_fresh, BASE_BODY), Err(Denial::Forbidden));
    let mut c_after_1030 = ClaimBuilder::new(&aud, 5);
    c_after_1030.iat = 1030;
    c_after_1030.exp = 1060;
    assert!(
        gate.verify(&c_after_1030.sign(&keypair, BASE_BODY), BASE_BODY)
            .is_ok()
    );

    // At 1049, h_1050 is still unexpired and still rejected as replay.
    clock.set_wall(Some(Duration::from_secs(1049)));
    assert_eq!(gate.verify(&h_1050, BASE_BODY), Err(Denial::Forbidden));
}

#[test]
fn wall_clock_rollback_and_boot_monotonic_conversion_stability() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let boot_wall = Duration::from_secs(1000) + Duration::from_millis(900);
    let (gate, clock, boot_mono) = gate_with_fake_clock(&config, Some(boot_wall), 16);
    let aud = gate.audience().to_owned();

    // First request at 1000.9 with a rolling window until 1600.
    let mut old_claim = ClaimBuilder::new(&aud, 1);
    old_claim.rolling_5h = r#"{"tps":25,"until":1600}"#.to_owned();
    let old_header = old_claim.sign(&keypair, BASE_BODY);
    let first = gate
        .verify(&old_header, BASE_BODY)
        .expect("accept at 1000.9");

    // Subsecond jitter within the same integer Unix second (1000.1) is NOT a rollback.
    // Even if monotonic clock advances independently, window conversion stays bit-identical.
    clock.set_wall(Some(Duration::from_secs(1000) + Duration::from_millis(100)));
    clock.advance_mono(Duration::from_millis(777));
    let mut second_claim = ClaimBuilder::new(&aud, 2);
    second_claim.rolling_5h = r#"{"tps":25,"until":1600}"#.to_owned();
    let second = gate
        .verify(&second_claim.sign(&keypair, BASE_BODY), BASE_BODY)
        .expect("same integer second allowed");
    assert_eq!(first.rolling, second.rolling);
    assert_eq!(
        first.rolling.unwrap().until,
        boot_mono + (Duration::from_secs(1600) - boot_wall)
    );

    // Advance to 1020.9: prunes old_header (exp=1020) and advances last_second to 1020.
    clock.set_wall(Some(Duration::from_secs(1020) + Duration::from_millis(900)));
    clock.advance_mono(Duration::from_secs(25));
    let mut third_claim = ClaimBuilder::new(&aud, 3);
    third_claim.iat = 1020;
    third_claim.exp = 1030;
    third_claim.rolling_5h = r#"{"tps":25,"until":1600}"#.to_owned();
    let third = gate
        .verify(&third_claim.sign(&keypair, BASE_BODY), BASE_BODY)
        .expect("accept at 1020.9");
    assert_eq!(first.rolling, third.rolling);

    // Roll wall clock back to 1019.9: both pruned old grant and fresh grant fail closed with 503.
    clock.set_wall(Some(Duration::from_secs(1019) + Duration::from_millis(900)));
    assert_eq!(
        gate.verify(&old_header, BASE_BODY),
        Err(Denial::Unavailable)
    );
    let fresh_at_rollback = ClaimBuilder::new(&aud, 4).sign(&keypair, BASE_BODY);
    assert_eq!(
        gate.verify(&fresh_at_rollback, BASE_BODY),
        Err(Denial::Unavailable)
    );

    // Pre-epoch wall clock also fails closed with 503.
    clock.set_wall(None);
    assert_eq!(
        gate.verify(&fresh_at_rollback, BASE_BODY),
        Err(Denial::Unavailable)
    );

    // Recovery back to 1020.0: old grant (exp=1020) is rejected with 403; fresh grant succeeds.
    clock.set_wall(Some(Duration::from_secs(1020)));
    assert_eq!(gate.verify(&old_header, BASE_BODY), Err(Denial::Forbidden));
    let mut recovered = ClaimBuilder::new(&aud, 5);
    recovered.iat = 1020;
    recovered.exp = 1030;
    assert!(
        gate.verify(&recovered.sign(&keypair, BASE_BODY), BASE_BODY)
            .is_ok()
    );
}

#[test]
fn concurrent_duplicate_race_and_cross_second_verification_are_atomic_and_stable() {
    let keypair = Arc::new(synthetic_keypair(&TEST_SEED_PRIMARY));
    let config = test_config(&keypair);
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 128);
    let gate = Arc::new(gate);

    // 1. 16 threads submit the exact same valid signed grant simultaneously.
    let shared_header = Arc::new(ClaimBuilder::new(gate.audience(), 1).sign(&keypair, BASE_BODY));
    let start = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for _ in 0..16 {
        let g = Arc::clone(&gate);
        let h = Arc::clone(&shared_header);
        let b = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            b.wait();
            g.verify(&h, BASE_BODY)
        }));
    }
    let mut accepted = 0usize;
    let mut forbidden = 0usize;
    for handle in handles {
        match handle.join().unwrap() {
            Ok(_) => accepted += 1,
            Err(Denial::Forbidden) => forbidden += 1,
            Err(other) => panic!("unexpected denial under concurrent replay race: {other:?}"),
        }
    }
    assert_eq!(accepted, 1);
    assert_eq!(forbidden, 15);

    // 2. Concurrent distinct grants while wall clock advances across integer seconds.
    let threads = 12usize;
    let start2 = Arc::new(Barrier::new(threads + 1));
    let mut handles = Vec::new();
    for idx in 0..threads {
        let g = Arc::clone(&gate);
        let kp = Arc::clone(&keypair);
        let b = Arc::clone(&start2);
        handles.push(thread::spawn(move || {
            let mut claim = ClaimBuilder::new(g.audience(), 100 + idx as u64);
            claim.iat = 1000;
            claim.exp = 1050;
            claim.rolling_5h = r#"{"tps":15,"until":2000}"#.to_owned();
            let header = claim.sign(&kp, BASE_BODY);
            b.wait();
            g.verify(&header, BASE_BODY)
        }));
    }
    start2.wait();
    for sec in 1001..=1005 {
        clock.set_wall(Some(Duration::from_secs(sec)));
    }
    let mut untils = Vec::with_capacity(threads);
    for handle in handles {
        let grant = handle
            .join()
            .unwrap()
            .expect("concurrent verification across advancing second must succeed");
        untils.push(grant.rolling.unwrap().until);
    }
    assert!(untils.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn body_controls_size_duplicates_aliases_and_precedence_are_enforced() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 2);
    let aud = gate.audience().to_owned();

    // 1. Body over 64 MiB returns 413 TooLarge.
    let oversize_body = vec![b' '; MAX_BODY_BYTES + 1];
    let dummy_header = ClaimBuilder::new(&aud, 1).sign(&keypair, BASE_BODY);
    assert_eq!(
        gate.verify(&dummy_header, &oversize_body),
        Err(Denial::TooLarge)
    );

    // 2. Every forbidden top-level control field, escaped variants, core_parameters.overlay_slot,
    //    invalid n / use_beam_search, duplicate keys (top-level & nested), NaN, missing/non-string model.
    let mut serial = 10u64;
    let bad_bodies: Vec<Vec<u8>> = vec![
        br#"{"model":"stock","priority":-1}"#.to_vec(),
        br#"{"model":"stock","priority":null}"#.to_vec(),
        br#"{"model":"stock","\u0070riority":0}"#.to_vec(),
        br#"{"model":"stock","qos":"vip"}"#.to_vec(),
        br#"{"model":"stock","vllm_xargs":{}}"#.to_vec(),
        br#"{"model":"stock","extra_args":{}}"#.to_vec(),
        br#"{"model":"stock","kv_transfer_params":{}}"#.to_vec(),
        br#"{"model":"stock","ec_transfer_params":{}}"#.to_vec(),
        br#"{"model":"stock","request_id":"forged"}"#.to_vec(),
        br#"{"model":"stock","session_id":"forged"}"#.to_vec(),
        br#"{"model":"stock","cache_salt":"forged"}"#.to_vec(),
        br#"{"model":"stock","best_of":1}"#.to_vec(),
        br#"{"model":"stock","overlay_slot":1}"#.to_vec(),
        br#"{"model":"stock","weightless_steer":true}"#.to_vec(),
        br#"{"model":"stock","_grammar_from_parser":true}"#.to_vec(),
        br#"{"model":"stock","_spark_qos_v1":null}"#.to_vec(),
        br#"{"model":"stock","untrusted_spans":[[0,1]]}"#.to_vec(),
        br#"{"model":"stock","\u0075ntrusted_spans":[[0,1]]}"#.to_vec(),
        br#"{"model":"stock","untrusted_image_indices":[0]}"#.to_vec(),
        br#"{"model":"stock","\u0075ntrusted_image_indices":[0]}"#.to_vec(),
        br#"{"model":"stock","$serde_json::private::RawValue":"1"}"#.to_vec(),
        br#"{"model":"stock","\u0024serde_json::private::RawValue":"1"}"#.to_vec(),
        br#"{"model":"stock","messages":[{"content":{"$serde_json::private::RawValue":"x"}}]}"#
            .to_vec(),
        br#"{"model":"stock","core_parameters":{"overlay_slot":1}}"#.to_vec(),
        br#"{"model":"stock","core_parameters":{"\u006fverlay_slot":null}}"#.to_vec(),
        br#"{"model":"stock","n":0}"#.to_vec(),
        br#"{"model":"stock","n":2}"#.to_vec(),
        br#"{"model":"stock","n":1.0}"#.to_vec(),
        br#"{"model":"stock","n":1e0}"#.to_vec(),
        br#"{"model":"stock","n":true}"#.to_vec(),
        br#"{"model":"stock","n":null}"#.to_vec(),
        br#"{"model":"stock","n":"1"}"#.to_vec(),
        br#"{"model":"stock","\u006e":2}"#.to_vec(),
        br#"{"model":"stock","use_beam_search":true}"#.to_vec(),
        br#"{"model":"stock","use_beam_search":null}"#.to_vec(),
        br#"{"model":"stock","use_beam_search":0}"#.to_vec(),
        br#"{"model":"stock","model":"stock"}"#.to_vec(),
        br#"{"model":"stock","\u006dodel":"stock"}"#.to_vec(),
        br#"{"model":"stock","n":1,"n":1}"#.to_vec(),
        br#"{"model":"stock","messages":[{"role":"user","role":"assistant"}]}"#.to_vec(),
        br#"{"model":"stock","chat_template_kwargs":{"a":1,"\u0061":2}}"#.to_vec(),
        br#"{"model":"stock","core_parameters":{"a":1,"a":2}}"#.to_vec(),
        br#"{"model":"stock","temperature":NaN}"#.to_vec(),
        br#"{"model":"stock","temperature":Infinity}"#.to_vec(),
        br#"{"messages":[]}"#.to_vec(),
        br#"{"model":null,"messages":[]}"#.to_vec(),
        br#"{"model":123,"messages":[]}"#.to_vec(),
        br#"{"model":["stock"],"messages":[]}"#.to_vec(),
        br#"[{"model":"stock"}]"#.to_vec(),
        br#"{"model":"stock"} {}"#.to_vec(),
        b"\xff\xfe".to_vec(),
        format!(
            r#"{{"model":"stock","deep":{}{}}}"#,
            "[".repeat(200),
            "]".repeat(200)
        )
        .into_bytes(),
    ];

    for bad_body in bad_bodies {
        serial += 1;
        let header = ClaimBuilder::new(&aud, serial).sign(&keypair, &bad_body);
        assert_eq!(
            gate.verify(&header, &bad_body),
            Err(Denial::BadRequest),
            "bad body must return BadRequest: {:?}",
            String::from_utf8_lossy(&bad_body)
        );
    }

    // Rejected bad bodies must not have polluted the 2-slot replay cache.
    assert!(gate.replay.lock().unwrap().used.is_empty());

    // 3. Body model != claim target returns 403 Forbidden (not 400).
    let wrong_target_body = br#"{"model":"alt","messages":[]}"#;
    let mismatch_header = ClaimBuilder::new(&aud, 900).sign(&keypair, wrong_target_body);
    assert_eq!(
        gate.verify(&mismatch_header, wrong_target_body),
        Err(Denial::Forbidden)
    );
    assert!(gate.replay.lock().unwrap().used.is_empty());

    // 4. Expired grant with malformed body returns 403 Forbidden (not 400 BadRequest).
    let bad_body = br#"{"model":"stock","priority":-1}"#;
    let mut expired_claim = ClaimBuilder::new(&aud, 901);
    expired_claim.iat = 950;
    expired_claim.exp = 1000;
    let expired_header = expired_claim.sign(&keypair, bad_body);
    assert_eq!(
        gate.verify(&expired_header, bad_body),
        Err(Denial::Forbidden)
    );

    // 5. Clock rollback with malformed body returns 503 Unavailable (not 400 BadRequest).
    clock.set_wall(Some(Duration::from_secs(999)));
    let rollback_header = ClaimBuilder::new(&aud, 902).sign(&keypair, bad_body);
    assert_eq!(
        gate.verify(&rollback_header, bad_body),
        Err(Denial::Unavailable)
    );
}

#[test]
fn preflight_skips_body_validation_on_expired_future_replayed_rollback_and_saturated() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let body_checks = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&body_checks);
    let gate = Gate::with_clock_and_limit(&config, clock.clone(), 1)
        .expect("construct test gate")
        .with_body_hooks(
            Some(Arc::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
            })),
            None,
        );
    let aud = gate.audience().to_owned();
    let truncated_body = br#"{"model":"stock","#;

    // Expired grant over truncated JSON fails in preflight without executing validate_body.
    let mut expired = ClaimBuilder::new(&aud, 1);
    expired.iat = 950;
    expired.exp = 1000;
    assert_eq!(
        gate.verify(&expired.sign(&keypair, truncated_body), truncated_body),
        Err(Denial::Forbidden)
    );
    assert_eq!(body_checks.load(Ordering::SeqCst), 0);

    // Future iat over truncated JSON fails in preflight without executing validate_body.
    let mut future = ClaimBuilder::new(&aud, 2);
    future.iat = 1001;
    future.exp = 1030;
    assert_eq!(
        gate.verify(&future.sign(&keypair, truncated_body), truncated_body),
        Err(Denial::Forbidden)
    );
    assert_eq!(body_checks.load(Ordering::SeqCst), 0);

    // One valid request consumes the single replay slot and runs validate_body exactly once.
    let live_header = ClaimBuilder::new(&aud, 3).sign(&keypair, BASE_BODY);
    assert!(gate.verify(&live_header, BASE_BODY).is_ok());
    assert_eq!(body_checks.load(Ordering::SeqCst), 1);

    // Replay of the live nonce returns Forbidden in preflight without re-validating body.
    assert_eq!(
        gate.verify(&live_header, BASE_BODY),
        Err(Denial::Forbidden)
    );
    assert_eq!(body_checks.load(Ordering::SeqCst), 1);

    // Saturated replay store returns Unavailable in preflight before touching truncated body.
    let fresh_saturated = ClaimBuilder::new(&aud, 4).sign(&keypair, truncated_body);
    assert_eq!(
        gate.verify(&fresh_saturated, truncated_body),
        Err(Denial::Unavailable)
    );
    assert_eq!(body_checks.load(Ordering::SeqCst), 1);

    // Clock rollback returns Unavailable in preflight before touching truncated body.
    clock.set_wall(Some(Duration::from_secs(999)));
    let fresh_rollback = ClaimBuilder::new(&aud, 5).sign(&keypair, truncated_body);
    assert_eq!(
        gate.verify(&fresh_rollback, truncated_body),
        Err(Denial::Unavailable)
    );
    assert_eq!(body_checks.load(Ordering::SeqCst), 1);
}

#[test]
fn post_validation_atomic_recheck_rejects_rollback_expiry_replay_and_saturation_races() {
    let keypair = Arc::new(synthetic_keypair(&TEST_SEED_PRIMARY));
    let config = test_config(&keypair);

    // 1. Wall-clock rollback injected after body validation fails closed without committing nonce.
    let rollback_clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let inject_rollback = Arc::clone(&rollback_clock);
    let rollback_gate = Gate::with_clock_and_limit(&config, rollback_clock, 8)
        .expect("rollback gate")
        .with_body_hooks(
            None,
            Some(Arc::new(move || {
                inject_rollback.set_wall(Some(Duration::from_secs(999)));
            })),
        );
    let rollback_hdr = ClaimBuilder::new(rollback_gate.audience(), 1).sign(&keypair, BASE_BODY);
    assert_eq!(
        rollback_gate.verify(&rollback_hdr, BASE_BODY),
        Err(Denial::Unavailable)
    );
    assert!(rollback_gate.replay.lock().unwrap().used.is_empty());

    // 2. Pre-epoch clock injected after body validation fails closed without committing nonce.
    let pre_epoch_clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let inject_none = Arc::clone(&pre_epoch_clock);
    let pre_epoch_gate = Gate::with_clock_and_limit(&config, pre_epoch_clock, 8)
        .expect("pre-epoch gate")
        .with_body_hooks(
            None,
            Some(Arc::new(move || {
                inject_none.set_wall(None);
            })),
        );
    let pre_epoch_hdr =
        ClaimBuilder::new(pre_epoch_gate.audience(), 2).sign(&keypair, BASE_BODY);
    assert_eq!(
        pre_epoch_gate.verify(&pre_epoch_hdr, BASE_BODY),
        Err(Denial::Unavailable)
    );
    assert!(pre_epoch_gate.replay.lock().unwrap().used.is_empty());

    // 3. Grant expiring during unlocked body validation fails with Forbidden without committing.
    let expiry_clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let inject_expiry = Arc::clone(&expiry_clock);
    let expiry_gate = Gate::with_clock_and_limit(&config, expiry_clock, 8)
        .expect("expiry gate")
        .with_body_hooks(
            None,
            Some(Arc::new(move || {
                inject_expiry.set_wall(Some(Duration::from_secs(1001)));
            })),
        );
    let mut short_claim = ClaimBuilder::new(expiry_gate.audience(), 3);
    short_claim.iat = 990;
    short_claim.exp = 1001;
    assert_eq!(
        expiry_gate.verify(&short_claim.sign(&keypair, BASE_BODY), BASE_BODY),
        Err(Denial::Forbidden)
    );
    assert!(expiry_gate.replay.lock().unwrap().used.is_empty());

    // 4. Two threads passing preflight concurrently with the same nonce: exactly one commits.
    let dup_clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let dup_barrier = Arc::new(Barrier::new(2));
    let wait_dup = Arc::clone(&dup_barrier);
    let dup_gate = Arc::new(
        Gate::with_clock_and_limit(&config, dup_clock, 8)
            .expect("dup gate")
            .with_body_hooks(
                None,
                Some(Arc::new(move || {
                    wait_dup.wait();
                })),
            ),
    );
    let shared_hdr = Arc::new(ClaimBuilder::new(dup_gate.audience(), 4).sign(&keypair, BASE_BODY));
    let mut dup_handles = Vec::new();
    for _ in 0..2 {
        let g = Arc::clone(&dup_gate);
        let h = Arc::clone(&shared_hdr);
        dup_handles.push(thread::spawn(move || g.verify(&h, BASE_BODY)));
    }
    let mut dup_ok = 0usize;
    let mut dup_forbidden = 0usize;
    for handle in dup_handles {
        match handle.join().unwrap() {
            Ok(_) => dup_ok += 1,
            Err(Denial::Forbidden) => dup_forbidden += 1,
            Err(other) => panic!("unexpected denial in post-preflight duplicate race: {other:?}"),
        }
    }
    assert_eq!(dup_ok, 1);
    assert_eq!(dup_forbidden, 1);
    assert_eq!(dup_gate.replay.lock().unwrap().used.len(), 1);

    // 5. Two threads passing preflight concurrently for the last replay slot: one commits, one 503.
    let sat_clock = FakeClock::new(Some(Duration::from_secs(1000)), Instant::now());
    let sat_barrier = Arc::new(Barrier::new(2));
    let wait_sat = Arc::clone(&sat_barrier);
    let sat_gate = Arc::new(
        Gate::with_clock_and_limit(&config, sat_clock, 1)
            .expect("sat gate")
            .with_body_hooks(
                None,
                Some(Arc::new(move || {
                    wait_sat.wait();
                })),
            ),
    );
    let hdr_a = Arc::new(ClaimBuilder::new(sat_gate.audience(), 5).sign(&keypair, BASE_BODY));
    let hdr_b = Arc::new(ClaimBuilder::new(sat_gate.audience(), 6).sign(&keypair, BASE_BODY));
    let mut sat_handles = Vec::new();
    for hdr in [hdr_a, hdr_b] {
        let g = Arc::clone(&sat_gate);
        sat_handles.push(thread::spawn(move || g.verify(&hdr, BASE_BODY)));
    }
    let mut sat_ok = 0usize;
    let mut sat_unavailable = 0usize;
    for handle in sat_handles {
        match handle.join().unwrap() {
            Ok(_) => sat_ok += 1,
            Err(Denial::Unavailable) => sat_unavailable += 1,
            Err(other) => {
                panic!("unexpected denial in post-preflight saturation race: {other:?}")
            }
        }
    }
    assert_eq!(sat_ok, 1);
    assert_eq!(sat_unavailable, 1);
    assert_eq!(sat_gate.replay.lock().unwrap().used.len(), 1);
}

#[test]
fn compact_key_set_handles_large_objects_overflow_keys_and_escaped_duplicates() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let (gate, _clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 32);
    let aud = gate.audience().to_owned();

    // Build a valid chat body spilling well past SMALL_KEY_CAP (8) at top level and in nested
    // objects, mixing short, empty, >62-byte, and \uXXXX-escaped keys.
    let long_key = "L".repeat(70);
    let mut top_fields = vec![
        r#""model":"stock""#.to_owned(),
        "\"\":0".to_owned(),
        format!(r#""{long_key}":1"#),
        r#""\u0065scaped_unique":2"#.to_owned(),
    ];
    for i in 0..64 {
        top_fields.push(format!(r#""k{i}":{i}"#));
    }
    let nested_fields: Vec<String> = (0..32).map(|i| format!(r#""n{i}":{i}"#)).collect();
    top_fields.push(format!(r#""nested":{{{}}}"#, nested_fields.join(",")));
    let extra_fields: Vec<String> = (0..16).map(|i| format!(r#""p{i}":{i}.0"#)).collect();
    top_fields.push(format!(r#""extra_nested":{{{}}}"#, extra_fields.join(",")));
    let valid_large_body = format!("{{{}}}", top_fields.join(",")).into_bytes();

    let hdr = ClaimBuilder::new(&aud, 1).sign(&keypair, &valid_large_body);
    assert!(gate.verify(&hdr, &valid_large_body).is_ok());

    // Build invalid >8-key variants exercising every spill and overflow duplicate path.
    let prefix_12: String = (0..12)
        .map(|i| format!(r#""k{i}":{i}"#))
        .collect::<Vec<_>>()
        .join(",");
    let escaped_long = format!(r#"\u004c{}"#, "L".repeat(69));

    let bad_large_bodies: Vec<Vec<u8>> = vec![
        // Duplicate short key past SMALL_KEY_CAP at top level.
        format!(r#"{{"model":"stock",{prefix_12},"k10":99}}"#).into_bytes(),
        // Duplicate via \uXXXX escape past SMALL_KEY_CAP in nested object.
        format!(r#"{{"model":"stock","nested":{{{prefix_12},"\u006b11":99}}}}"#).into_bytes(),
        // Duplicate >62-byte unescaped overflow key past SMALL_KEY_CAP.
        format!(r#"{{"model":"stock",{prefix_12},"{long_key}":1,"{long_key}":2}}"#).into_bytes(),
        // Duplicate >62-byte key combining unescaped and \uXXXX-escaped forms.
        format!(r#"{{"model":"stock",{prefix_12},"{long_key}":1,"{escaped_long}":2}}"#)
            .into_bytes(),
        // Duplicate empty key past SMALL_KEY_CAP.
        format!(r#"{{"model":"stock",{prefix_12},"":1,"":2}}"#).into_bytes(),
        // Duplicate "model" past SMALL_KEY_CAP.
        format!(r#"{{"model":"stock",{prefix_12},"model":"stock"}}"#).into_bytes(),
        // Duplicate key past SMALL_KEY_CAP with mismatched model still yields BadRequest (400).
        format!(r#"{{"model":"alt",{prefix_12},"k3":99}}"#).into_bytes(),
        // Duplicate key past SMALL_KEY_CAP inside core_parameters.
        format!(r#"{{"model":"stock","core_parameters":{{{prefix_12},"k0":1}}}}"#).into_bytes(),
    ];

    for (idx, bad_body) in bad_large_bodies.into_iter().enumerate() {
        let h = ClaimBuilder::new(&aud, 10 + idx as u64).sign(&keypair, &bad_body);
        assert_eq!(
            gate.verify(&h, &bad_body),
            Err(Denial::BadRequest),
            "large-object duplicate body case {idx} must return BadRequest"
        );
    }
}

#[test]
fn preflight_header_rejects_malformed_duplicate_wrong_audience_target_and_time_bounds() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let boot_wall = Duration::from_secs(1000) + Duration::from_millis(900);
    let (gate, clock, _mono) = gate_with_fake_clock(&config, Some(boot_wall), 16);
    let aud = gate.audience().to_owned();

    let valid_claim = ClaimBuilder::new(&aud, 1);
    let valid_header = valid_claim.sign(&keypair, BASE_BODY);
    let dot = valid_header.iter().position(|&b| b == b'.').unwrap();
    let payload_b64 = &valid_header[..dot];
    let sig_b64 = &valid_header[dot + 1..];
    let payload_str = std::str::from_utf8(payload_b64).unwrap();
    let raw_sig = URL_SAFE_NO_PAD.decode(sig_b64).unwrap();

    // Malformed envelope framing, base64url, signature length, size limit, and payload UTF-8/JSON.
    let mut padded = valid_header.clone();
    padded.push(b'=');
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut non_canon_sig = valid_header.clone();
    let last_idx = alphabet
        .iter()
        .position(|&c| c == *non_canon_sig.last().unwrap())
        .unwrap();
    *non_canon_sig.last_mut().unwrap() = alphabet[last_idx ^ 1];
    let short_sig = format!("{payload_str}.{}", URL_SAFE_NO_PAD.encode(&raw_sig[..63])).into_bytes();
    let mut sig_65 = raw_sig.clone();
    sig_65.push(0);
    let long_sig = format!("{payload_str}.{}", URL_SAFE_NO_PAD.encode(&sig_65)).into_bytes();
    let bad_utf8_payload = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(b"\xff\xfe"),
        std::str::from_utf8(sig_b64).unwrap()
    )
    .into_bytes();
    let non_object_payload = sign_raw_claim(&keypair, b"[]", BASE_BODY);
    let max_payload_b64_len = MAX_HEADER_BYTES - 1 - 86;
    let max_raw_claim_len = (max_payload_b64_len / 4) * 3;
    let mut claim_over = ClaimBuilder::new(&aud, 2).to_json();
    claim_over.resize(max_raw_claim_len + 1, b' ');
    let signed_over_limit = sign_raw_claim(&keypair, &claim_over, BASE_BODY);
    assert_eq!(signed_over_limit.len(), MAX_HEADER_BYTES + 1);
    let mut leading_space = vec![b' '];
    leading_space.extend_from_slice(&valid_header);
    let mut trailing_space = valid_header.clone();
    trailing_space.push(b' ');
    let mut extra_dot = valid_header.clone();
    extra_dot.extend_from_slice(b".extra");

    for bad_header in [
        b"".as_slice(),
        b"nodot".as_slice(),
        b".onlysig".as_slice(),
        b"onlypayload.".as_slice(),
        b"a+b.c/d".as_slice(),
        padded.as_slice(),
        non_canon_sig.as_slice(),
        short_sig.as_slice(),
        long_sig.as_slice(),
        bad_utf8_payload.as_slice(),
        non_object_payload.as_slice(),
        signed_over_limit.as_slice(),
        leading_space.as_slice(),
        trailing_space.as_slice(),
        extra_dot.as_slice(),
    ] {
        assert_eq!(gate.preflight_header(bad_header), Err(Denial::Forbidden));
    }

    // Duplicate keys (literal and unicode-escaped), trailing tokens, missing nullable fields,
    // unknown fields, and non-integer numeric controls.
    let valid_json = String::from_utf8(ClaimBuilder::new(&aud, 3).to_json()).unwrap();
    let dup_v = format!("{},\"v\":1}}", &valid_json[..valid_json.len() - 1]);
    let dup_escaped = format!("{},\"\\u0076\":1}}", &valid_json[..valid_json.len() - 1]);
    let dup_nullable = format!(
        "{},\"max_concurrent\":null}}",
        &valid_json[..valid_json.len() - 1]
    );
    let trailing_json = format!("{valid_json} {{}}");
    let unknown_field = format!("{},\"extra\":1}}", &valid_json[..valid_json.len() - 1]);
    let missing_monthly = valid_json.replace(r#","monthly":null"#, "");
    let float_v = valid_json.replacen(r#""v":1"#, r#""v":1.0"#, 1);
    let exp_rev = valid_json.replacen(r#""revision":7"#, r#""revision":7e0"#, 1);
    let dup_rolling = valid_json.replacen(
        r#""rolling_5h":null"#,
        r#""rolling_5h":{"tps":5,"\u0074ps":5,"until":1100}"#,
        1,
    );
    let dup_monthly = valid_json.replacen(
        r#""monthly":null"#,
        r#""monthly":{"tps":5,"until":1100,"until":1100}"#,
        1,
    );
    for bad_claim in [
        dup_v,
        dup_escaped,
        dup_nullable,
        trailing_json,
        unknown_field,
        missing_monthly,
        float_v,
        exp_rev,
        dup_rolling,
        dup_monthly,
    ] {
        let header = sign_raw_claim(&keypair, bad_claim.as_bytes(), BASE_BODY);
        assert_eq!(gate.preflight_header(&header), Err(Denial::Forbidden));
    }

    // Wrong / post-restart audience, unknown target, and mismatched target->model mapping.
    let restarted_gate = Gate::new(&config).expect("restarted listener");
    let wrong_aud = ClaimBuilder::new(restarted_gate.audience(), 10).sign(&keypair, BASE_BODY);
    assert_eq!(gate.preflight_header(&wrong_aud), Err(Denial::Forbidden));

    let mut unknown_target = ClaimBuilder::new(&aud, 11);
    unknown_target.target = "unlisted".to_owned();
    assert_eq!(
        gate.preflight_header(&unknown_target.sign(&keypair, BASE_BODY)),
        Err(Denial::Forbidden)
    );

    let mut mismatched_model = ClaimBuilder::new(&aud, 12);
    mismatched_model.target = "stock".to_owned();
    mismatched_model.model = "warm".to_owned();
    assert_eq!(
        gate.preflight_header(&mismatched_model.sign(&keypair, BASE_BODY)),
        Err(Denial::Forbidden)
    );

    // Time bounds: expired, future, zero-duration, >60s window rejected; boundaries & same-second accepted.
    for (serial, iat, exp) in [
        (20, 950, 1000), // exp == now
        (21, 950, 999),  // exp < now
        (22, 1001, 1030), // iat > now
        (23, 1000, 1000), // exp == iat
        (24, 990, 1051), // exp - iat == 61
    ] {
        let mut c = ClaimBuilder::new(&aud, serial);
        c.iat = iat;
        c.exp = exp;
        assert_eq!(
            gate.preflight_header(&c.sign(&keypair, BASE_BODY)),
            Err(Denial::Forbidden)
        );
    }

    let mut min_window = ClaimBuilder::new(&aud, 25);
    min_window.iat = 1000;
    min_window.exp = 1001;
    assert_eq!(
        gate.preflight_header(&min_window.sign(&keypair, BASE_BODY)),
        Ok(())
    );

    let mut max_window = ClaimBuilder::new(&aud, 26);
    max_window.iat = 1000;
    max_window.exp = 1060;
    assert_eq!(
        gate.preflight_header(&max_window.sign(&keypair, BASE_BODY)),
        Ok(())
    );

    // Same integer Unix second (1000.9 -> 1000.1) is not a rollback.
    clock.set_wall(Some(Duration::from_secs(1000) + Duration::from_millis(100)));
    assert_eq!(gate.preflight_header(&valid_header), Ok(()));

    // Advance via authenticated verify to set last_second = 1020, then roll clock back to 1019.9.
    clock.set_wall(Some(Duration::from_secs(1020)));
    let mut at_1020 = ClaimBuilder::new(&aud, 27);
    at_1020.iat = 1020;
    at_1020.exp = 1050;
    assert!(gate.verify(&at_1020.sign(&keypair, BASE_BODY), BASE_BODY).is_ok());

    clock.set_wall(Some(Duration::from_secs(1019) + Duration::from_millis(900)));
    // Rollback takes precedence over expiry on valid-structure headers (matching verify).
    assert_eq!(gate.preflight_header(&valid_header), Err(Denial::Unavailable));
    let fresh_rollback = ClaimBuilder::new(&aud, 28).sign(&keypair, BASE_BODY);
    assert_eq!(
        gate.preflight_header(&fresh_rollback),
        Err(Denial::Unavailable)
    );
    // Malformed or wrong-audience headers still return Forbidden even during rollback.
    assert_eq!(gate.preflight_header(&wrong_aud), Err(Denial::Forbidden));
    assert_eq!(gate.preflight_header(b"malformed"), Err(Denial::Forbidden));

    // Pre-epoch wall clock fails valid-structure headers with Unavailable and malformed with Forbidden.
    clock.set_wall(None);
    assert_eq!(
        gate.preflight_header(&fresh_rollback),
        Err(Denial::Unavailable)
    );
    assert_eq!(gate.preflight_header(b"malformed"), Err(Denial::Forbidden));
}

#[test]
fn preflight_header_handles_replay_saturation_expiry_and_bad_signature_boundaries() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let wrong_key = synthetic_keypair(&TEST_SEED_SECONDARY);
    let config = test_config(&keypair);

    // 1. Real SystemClock fixture: preflight -> verify -> subsequent preflight/verify reject replay.
    let live_gate = Gate::new(&config).expect("real-clock gate");
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let mut live_claim = ClaimBuilder::new(live_gate.audience(), 1);
    live_claim.iat = now_secs;
    live_claim.exp = now_secs + 30;
    let live_header = live_claim.sign(&keypair, BASE_BODY);
    assert_eq!(live_gate.preflight_header(&live_header), Ok(()));
    assert_eq!(live_gate.preflight_header(&live_header), Ok(()));
    assert!(live_gate.verify(&live_header, BASE_BODY).is_ok());
    assert_eq!(
        live_gate.preflight_header(&live_header),
        Err(Denial::Forbidden)
    );
    assert_eq!(
        live_gate.verify(&live_header, BASE_BODY),
        Err(Denial::Forbidden)
    );

    // 2. Bad signature vs preflight: preflight cannot verify body-bound Ed25519 without exact body,
    //    so a fresh schema-valid forged header passes preflight, fails verify, and does not poison nonce.
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 2);
    let aud = gate.audience().to_owned();

    let forged_claim = ClaimBuilder::new(&aud, 10);
    let forged_wrong_key = forged_claim.sign(&wrong_key, BASE_BODY);
    assert_eq!(gate.preflight_header(&forged_wrong_key), Ok(()));
    assert_eq!(
        gate.verify(&forged_wrong_key, BASE_BODY),
        Err(Denial::Forbidden)
    );
    assert!(gate.replay.lock().unwrap().used.is_empty());

    // Genuine signature on the same nonce succeeds after the forged attempt.
    let genuine_header = forged_claim.sign(&keypair, BASE_BODY);
    assert_eq!(gate.preflight_header(&genuine_header), Ok(()));
    assert!(gate.verify(&genuine_header, BASE_BODY).is_ok());

    // Forged signature on an already-replayed or expired claim is still rejected by preflight.
    assert_eq!(
        gate.preflight_header(&forged_wrong_key),
        Err(Denial::Forbidden)
    );
    let mut forged_expired = ClaimBuilder::new(&aud, 11);
    forged_expired.iat = 950;
    forged_expired.exp = 1000;
    assert_eq!(
        gate.preflight_header(&forged_expired.sign(&wrong_key, BASE_BODY)),
        Err(Denial::Forbidden)
    );

    // 3. Saturation & expiry-aware read-only capacity check (replay_limit = 2, 1 slot already used above).
    let mut c_1010 = ClaimBuilder::new(&aud, 12);
    c_1010.iat = 995;
    c_1010.exp = 1010;
    let h_1010 = c_1010.sign(&keypair, BASE_BODY);
    assert!(gate.verify(&h_1010, BASE_BODY).is_ok());

    // Now cache holds 2/2 live grants: genuine_header (exp=1020) and h_1010 (exp=1010).
    let mut c_fresh = ClaimBuilder::new(&aud, 13);
    c_fresh.iat = 1000;
    c_fresh.exp = 1040;
    let h_fresh = c_fresh.sign(&keypair, BASE_BODY);

    // Live replays take Forbidden precedence over saturation; fresh grant fails with Unavailable.
    assert_eq!(gate.preflight_header(&h_1010), Err(Denial::Forbidden));
    assert_eq!(
        gate.preflight_header(&genuine_header),
        Err(Denial::Forbidden)
    );
    assert_eq!(gate.preflight_header(&h_fresh), Err(Denial::Unavailable));
    assert_eq!(gate.preflight_header(b"bad"), Err(Denial::Forbidden));

    // Advance wall clock to 1010 WITHOUT calling verify: h_1010 is expired in-place (unpruned).
    // Read-only preflight must NOT wedge at 503 or falsely reject reused expired nonce, and must
    // still reject the unexpired genuine_header (exp=1020) without mutating ReplayState.
    clock.set_wall(Some(Duration::from_secs(1010)));
    assert_eq!(gate.preflight_header(&h_fresh), Ok(()));
    assert_eq!(
        gate.preflight_header(&genuine_header),
        Err(Denial::Forbidden)
    );
    let mut reissued_12 = ClaimBuilder::new(&aud, 12);
    reissued_12.iat = 1010;
    reissued_12.exp = 1040;
    assert_eq!(
        gate.preflight_header(&reissued_12.sign(&keypair, BASE_BODY)),
        Ok(())
    );
    {
        let state = gate.replay.lock().unwrap();
        assert_eq!(state.used.len(), 2);
        assert_eq!(state.last_second, 1000);
    }

    // Authoritative verify prunes expired h_1010, accepts h_fresh, and advances last_second = 1010.
    assert!(gate.verify(&h_fresh, BASE_BODY).is_ok());
    assert_eq!(gate.replay.lock().unwrap().last_second, 1010);
}

#[test]
fn preflight_header_is_strictly_non_consuming_and_non_poisoning() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let wrong_key = synthetic_keypair(&TEST_SEED_SECONDARY);
    let config = test_config(&keypair);
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 2);
    let aud = gate.audience().to_owned();

    // Advance clock to 1050 and send many unverified/valid-looking/invalid headers exceeding replay_limit.
    clock.set_wall(Some(Duration::from_secs(1050)));
    for serial in 1..=25u64 {
        let mut claim = ClaimBuilder::new(&aud, serial);
        claim.iat = 1040;
        claim.exp = 1080;
        assert_eq!(
            gate.preflight_header(&claim.sign(&wrong_key, BASE_BODY)),
            Ok(())
        );
    }
    assert_eq!(gate.preflight_header(b"garbage"), Err(Denial::Forbidden));
    let wrong_aud = ClaimBuilder::new("00000000000000000000000000000000", 99)
        .sign(&wrong_key, BASE_BODY);
    assert_eq!(gate.preflight_header(&wrong_aud), Err(Denial::Forbidden));

    // ReplayState must remain completely untouched: no nonces inserted, last_second still 1000.
    {
        let state = gate.replay.lock().unwrap();
        assert!(state.used.is_empty());
        assert!(state.expiry.is_empty());
        assert_eq!(state.last_second, 1000);
    }

    // Stepping wall clock to 1040 (still >= boot 1000) succeeds because preflight did not advance last_second.
    clock.set_wall(Some(Duration::from_secs(1040)));
    let mut auth_claim = ClaimBuilder::new(&aud, 1);
    auth_claim.iat = 1030;
    auth_claim.exp = 1060;
    let auth_header = auth_claim.sign(&keypair, BASE_BODY);
    assert_eq!(gate.preflight_header(&auth_header), Ok(()));
    assert!(gate.verify(&auth_header, BASE_BODY).is_ok());
    assert_eq!(gate.replay.lock().unwrap().last_second, 1040);

    // Once authenticated verify advances last_second to 1040, rollback to 1039 fails closed.
    clock.set_wall(Some(Duration::from_secs(1039)));
    let mut next_claim = ClaimBuilder::new(&aud, 2);
    next_claim.iat = 1030;
    next_claim.exp = 1060;
    let next_header = next_claim.sign(&keypair, BASE_BODY);
    assert_eq!(
        gate.preflight_header(&next_header),
        Err(Denial::Unavailable)
    );
    assert_eq!(
        gate.verify(&next_header, BASE_BODY),
        Err(Denial::Unavailable)
    );
}

#[test]
fn preflight_header_and_verify_are_safe_under_concurrency() {
    let keypair = Arc::new(synthetic_keypair(&TEST_SEED_PRIMARY));
    let wrong_key = Arc::new(synthetic_keypair(&TEST_SEED_SECONDARY));
    let config = test_config(&keypair);
    let (gate, clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 128);
    let gate = Arc::new(gate);

    // 1. 8 threads run preflight + verify on the same valid grant while 8 threads run read-only
    //    preflight on distinct forged/malformed headers concurrently.
    let shared_header = Arc::new(ClaimBuilder::new(gate.audience(), 1).sign(&keypair, BASE_BODY));
    let barrier = Arc::new(Barrier::new(16));
    let mut verify_handles = Vec::new();
    for _ in 0..8 {
        let g = Arc::clone(&gate);
        let h = Arc::clone(&shared_header);
        let b = Arc::clone(&barrier);
        verify_handles.push(thread::spawn(move || {
            b.wait();
            if let Err(denial) = g.preflight_header(&h) {
                return Err(denial);
            }
            g.verify(&h, BASE_BODY)
        }));
    }
    let mut preflight_handles = Vec::new();
    for idx in 0..8u64 {
        let g = Arc::clone(&gate);
        let wk = Arc::clone(&wrong_key);
        let b = Arc::clone(&barrier);
        preflight_handles.push(thread::spawn(move || {
            let forged = ClaimBuilder::new(g.audience(), 50 + idx).sign(&wk, BASE_BODY);
            b.wait();
            assert_eq!(g.preflight_header(&forged), Ok(()));
            assert_eq!(g.preflight_header(b"bad.header"), Err(Denial::Forbidden));
        }));
    }

    let mut accepted = 0usize;
    let mut forbidden = 0usize;
    for handle in verify_handles {
        match handle.join().unwrap() {
            Ok(_) => accepted += 1,
            Err(Denial::Forbidden) => forbidden += 1,
            Err(other) => panic!("unexpected denial in concurrent preflight+verify race: {other:?}"),
        }
    }
    for handle in preflight_handles {
        handle.join().unwrap();
    }
    assert_eq!(accepted, 1);
    assert_eq!(forbidden, 7);
    assert_eq!(gate.replay.lock().unwrap().used.len(), 1);

    // 2. Concurrent preflight + verify on distinct grants while wall clock advances across seconds.
    let threads = 12usize;
    let barrier2 = Arc::new(Barrier::new(threads + 1));
    let mut handles = Vec::new();
    for idx in 0..threads {
        let g = Arc::clone(&gate);
        let kp = Arc::clone(&keypair);
        let b = Arc::clone(&barrier2);
        handles.push(thread::spawn(move || {
            let mut claim = ClaimBuilder::new(g.audience(), 200 + idx as u64);
            claim.iat = 1000;
            claim.exp = 1050;
            claim.rolling_5h = r#"{"tps":20,"until":2000}"#.to_owned();
            let header = claim.sign(&kp, BASE_BODY);
            b.wait();
            g.preflight_header(&header).expect("preflight succeeds");
            g.verify(&header, BASE_BODY)
        }));
    }
    barrier2.wait();
    for sec in 1001..=1005 {
        clock.set_wall(Some(Duration::from_secs(sec)));
    }
    let mut untils = Vec::with_capacity(threads);
    for handle in handles {
        let grant = handle
            .join()
            .unwrap()
            .expect("concurrent preflight+verify across advancing second must succeed");
        untils.push(grant.rolling.unwrap().until);
    }
    assert!(untils.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn pre_nonce_json_safety_and_lab_fields_do_not_consume_nonce() {
    let keypair = synthetic_keypair(&TEST_SEED_PRIMARY);
    let config = test_config(&keypair);
    let (gate, _clock, _mono) =
        gate_with_fake_clock(&config, Some(Duration::from_secs(1000)), 16);
    let aud = gate.audience().to_owned();

    // Depth 65 exceeds MAX_JSON_NESTING_DEPTH (64), while 64 is accepted by validate_json_safety.
    let deep_65 = format!(
        r#"{{"model":"stock","deep":{}{}}}"#,
        "[".repeat(crate::security::MAX_JSON_NESTING_DEPTH),
        "]".repeat(crate::security::MAX_JSON_NESTING_DEPTH)
    )
    .into_bytes();

    let rejected_cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "untrusted_spans",
            br#"{"model":"stock","untrusted_spans":[[0,4]],"messages":[]}"#.to_vec(),
        ),
        (
            "untrusted_spans_escaped",
            br#"{"model":"stock","\u0075ntrusted_spans":[[0,4]],"messages":[]}"#.to_vec(),
        ),
        (
            "untrusted_image_indices",
            br#"{"model":"stock","untrusted_image_indices":[0],"messages":[]}"#.to_vec(),
        ),
        (
            "untrusted_image_indices_escaped",
            br#"{"model":"stock","\u0075ntrusted_image_indices":[0],"messages":[]}"#.to_vec(),
        ),
        (
            "raw_value_literal_n9",
            br#"{"model":"stock","messages":[{"content":{"$serde_json::private::RawValue":"0"}}]}"#
                .to_vec(),
        ),
        (
            "raw_value_escaped_n9",
            br#"{"model":"stock","messages":[{"content":{"\u0024serde_json::private::RawValue":"0"}}]}"#
                .to_vec(),
        ),
        ("nesting_depth_65_n10", deep_65),
    ];

    for (idx, (label, bad_body)) in rejected_cases.into_iter().enumerate() {
        let serial = 500 + idx as u64;
        let bad_header = ClaimBuilder::new(&aud, serial).sign(&keypair, &bad_body);
        assert_eq!(
            gate.verify(&bad_header, &bad_body),
            Err(Denial::BadRequest),
            "{label} must fail with BadRequest before nonce commit"
        );
        // Reusing the exact same nonce on a valid body must succeed, proving the nonce was not consumed.
        let good_header = ClaimBuilder::new(&aud, serial).sign(&keypair, BASE_BODY);
        let grant = gate
            .verify(&good_header, BASE_BODY)
            .unwrap_or_else(|err| panic!("{label}: nonce {serial} was burned ({err:?})"));
        assert_eq!(grant.nonce, u128::from(serial).to_be_bytes());
    }
}
