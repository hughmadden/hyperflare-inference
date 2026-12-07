/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use std::fs::{self, File};
use std::net::TcpListener;
use std::os::unix::fs::symlink;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use clap::{CommandFactory, FromArgMatches};
use flare_helios::core::cache::{self as helios_cache, CoreSource, Root};
use flare_helios::core::{PayloadId, container, export as publish, schema::wire};
use flare_helios::runtime_core::Publisher;
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{Value, json};

use super::agent::tests::{
    Harness, fake_gpus, pair_accept_first, real_harness_with_script, record,
};
use super::agent::{Agent, DownloadRequest, exchange_hello};
use super::controller::{Controller, RunOptions};
use super::identity::Key;
use super::session::Session;
use super::store::{AgentDir, Node, Orbit};
use super::{PROTOCOL_VERSION, frame};

const COMMIT: &str = "0123456789012345678901234567890123456789";

fn shell_single_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn recorder_script(marker: &Path) -> String {
    let tmp = marker.with_extension("tmp");
    let tmp_quoted = shell_single_quote(tmp.to_str().unwrap());
    let dst_quoted = shell_single_quote(marker.to_str().unwrap());
    format!(
        "#!/bin/sh\nset -eu\n{{\n  printf 'CUDA_VISIBLE_DEVICES=%s\\n' \"${{CUDA_VISIBLE_DEVICES:-}}\"\n  for arg in \"$@\"; do\n    printf '%s\\n' \"$arg\"\n  done\n}} > {tmp_quoted}\nmv {tmp_quoted} {dst_quoted}\n"
    )
}

fn wait_for_marker(marker: &Path) -> Vec<String> {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if marker.is_file() {
            return fs::read_to_string(marker)
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect();
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("rank marker {} was not created in time", marker.display());
}

fn wait_for_group_exit(harness: &Harness, name: &str) -> Value {
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        let mut session = super::agent::tests::connect(harness, &harness.controller);
        let status: Value =
            serde_json::from_slice(&session.request(frame::STATUS, &json!({})).unwrap()).unwrap();
        if let Some(group) = status["groups"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|group| group["name"] == name && !group["exit"].is_null())
        {
            return group.clone();
        }
        thread::sleep(Duration::from_millis(20));
    }
    panic!("group {name} did not exit in time");
}

fn build_signed_repository_core(
    parent: &Path,
    name: &str,
    repository: &str,
    tp: u32,
    core_id_byte: u8,
    export_id: Option<&str>,
) -> (PathBuf, PathBuf, Publisher) {
    let core_dir = parent.join(name);
    fs::create_dir_all(&core_dir).unwrap();
    let key = Ed25519KeyPair::from_seed_unchecked(&[core_id_byte.wrapping_add(17); 32]).unwrap();
    let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    let publisher = Publisher {
        name: "Orbit Repo Test".into(),
        namespace: "owner".into(),
        public_key,
        development: false,
    };
    let contract = flare_helios::runtime_core::wire::ServingContract {
        model_id: repository.into(),
        identity: format!("{repository}-gb10"),
        max_sequence_tokens: 8,
        prefill_chunk_size: 1,
        pages: 1,
        state_rows: 1,
        page_tokens: 1,
        model_contract: Some(flare_helios::runtime_core::wire::ModelContract {
            vocabulary: 8,
            graphs: vec![flare_helios::runtime_core::wire::GraphContract {
                graph: "decode".into(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let graph = parent.join(format!("{name}-graph.bin"));
    fs::write(&graph, b"graph-bytes").unwrap();
    let ranks = (0..tp)
        .map(|rank| {
            let mut weights = vec![core_id_byte; 4096];
            weights[0] = tp as u8;
            weights[1] = rank as u8;
            let id = PayloadId::of(&weights);
            let raw = parent.join(format!("{name}-w-{rank}.bin"));
            fs::write(&raw, &weights).unwrap();
            publish::PublishRank {
                body: wire::RankBody {
                    rank,
                    deployment_id: format!("gb10-tp{tp}"),
                    context: Some(Default::default()),
                    allocations: vec![wire::Allocation {
                        name: "device-0".into(),
                        nbytes: weights.len() as u64,
                        alignment: 4096,
                        ..Default::default()
                    }],
                    initializers: vec![wire::Initializer {
                        allocation: "device-0".into(),
                        destination_offset: 0,
                        source: Some(wire::PayloadUse {
                            slice: Some(wire::PayloadSlice {
                                payload_id: id.as_bytes().to_vec(),
                                offset: 0,
                                nbytes: weights.len() as u64,
                            }),
                            role: wire::PayloadRole::Weights as i32,
                        }),
                    }],
                    graphs: vec![wire::Graph {
                        name: "decode".into(),
                        resource: 0,
                        node_count: 1,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                payloads: vec![publish::PublishPayload {
                    role: wire::PayloadRole::Weights,
                    relative: format!("weights/tp{tp}/rank-{rank}.safetensors"),
                    tensor: Some(container::COMPANION_TENSOR.into()),
                    source: container::Slice::new(
                        Arc::new(File::open(&raw).unwrap()),
                        0,
                        weights.len() as u64,
                    )
                    .unwrap(),
                    id,
                }],
                resources: vec![publish::PublishResource {
                    kind: wire::ExecutableKind::Graph,
                    path: graph.clone(),
                    nbytes: 11,
                }],
            }
        })
        .collect();
    let request = publish::PublishRequest {
        core: wire::CoreBody {
            model_identity: repository.into(),
            hardware_identity: "gb10".into(),
            frontend: Some(flare_helios::runtime_core::wire::FrontendSettings::default()),
            sampling_defaults: Some(
                flare_helios::runtime_core::wire::DefaultSamplingParameters::default(),
            ),
            publisher: Some(wire::PublisherMetadata {
                namespace: "owner".into(),
                official_source: format!("https://huggingface.co/{repository}"),
                development: false,
                ..Default::default()
            }),
            ..Default::default()
        },
        payloads: vec![],
        deployments: vec![publish::PublishDeployment {
            body: wire::DeploymentBody {
                deployment_id: format!("gb10-tp{tp}"),
                architecture: vec![12, 1],
                tensor_parallel: tp,
                contract: Some(contract),
                cluster: export_id.map(|id| flare_helios::runtime_core::wire::Cluster {
                    world: tp,
                    export_id: id.into(),
                }),
                ..Default::default()
            },
            ranks,
            payloads: vec![],
        }],
        core_id: [core_id_byte; 32],
        public_key,
        accepted: "owner".into(),
        no_weights: false,
    };
    publish::publish(&request, &key, publish::Destination::Directory(&core_dir)).unwrap();
    let profile = parent.join(format!("{name}-publisher.json"));
    fs::write(
        &profile,
        serde_json::to_vec(&vec![publisher.clone()]).unwrap(),
    )
    .unwrap();
    (core_dir, profile, publisher)
}

fn install_repository_entry(
    model_root: &Path,
    core_dir: &Path,
    publisher: &Publisher,
    repository: &str,
    revision: &str,
    tp: u32,
) -> PathBuf {
    let root = Root::open(model_root).unwrap();
    let metadata = flare_helios::core::reader::Metadata::open(core_dir).unwrap();
    let selections =
        crate::core_cache::select_deployments(&metadata, std::slice::from_ref(publisher), &[tp])
            .unwrap();
    let source = CoreSource::open(core_dir, std::slice::from_ref(publisher), selections[0])
        .unwrap()
        .union(std::slice::from_ref(publisher), &selections)
        .unwrap();
    let expected_envelope = source.verified()[0].envelope_digest();
    let model_key = helios_cache::model_key(repository).unwrap();
    let entry = root
        .install_core_staged(source, &model_key, &format!("entry-tp{tp}"))
        .unwrap();
    let options = crate::cli::HubOptions {
        revision: Some(revision.into()),
        core_cache: Some(model_root.to_path_buf()),
        offline: true,
        ..Default::default()
    };
    crate::hub::remember_download(
        model_root,
        repository,
        revision,
        COMMIT,
        "model.safetensors",
        &options,
        0,
        &entry,
        expected_envelope,
    )
    .unwrap();
    root.primary(&entry).unwrap()
}

fn parse_orbit_run_options(
    repository: &str,
    profile_path: &Path,
    publisher: &Publisher,
    trust_store: &Path,
    extra: &[&str],
) -> RunOptions {
    let mut argv = vec![
        "flare".to_owned(),
        "orbit".to_owned(),
        "run".to_owned(),
        "--detach".to_owned(),
        "--offline".to_owned(),
        "--publisher-keys".to_owned(),
        profile_path.to_str().unwrap().to_owned(),
        "--trust-store".to_owned(),
        trust_store.to_str().unwrap().to_owned(),
        "--dangerously-approve-key".to_owned(),
        publisher.fingerprint(),
        "--dangerously-accept-publisher".to_owned(),
        publisher.namespace.clone(),
    ];
    argv.extend(extra.iter().map(|arg| (*arg).to_owned()));
    argv.push(repository.to_owned());

    let matches = crate::cli::Cli::command()
        .try_get_matches_from(&argv)
        .unwrap();
    let parsed = crate::cli::Cli::from_arg_matches(&matches).unwrap();
    let crate::cli::Command::Orbit(orbit) = parsed.command else {
        panic!("expected orbit command");
    };
    let crate::cli::OrbitCommand::Run(run) = orbit.command else {
        panic!("expected orbit run");
    };
    let run_matches = matches
        .subcommand_matches("orbit")
        .unwrap()
        .subcommand_matches("run")
        .unwrap();
    RunOptions {
        name: run.name.clone(),
        persistent: run.persistent,
        nodes: run.nodes.clone(),
        gpus: if run_matches.value_source("gpus") != Some(clap::parser::ValueSource::CommandLine) {
            Vec::new()
        } else {
            run.serving.gpus.iter().map(|&g| g as u32).collect()
        },
        serving: run.rank_options(run_matches),
        config_memory_limit: run.config_memory_limit,
        rank_zero: run.rank_zero_options(),
        roce_ring: run.roce_ring,
        transfer_streams: run.transfer_streams,
        roce_chain: run.roce_chain,
        executable: run.executable.clone(),
        detach: run.detach,
        verify_weights: run.serving.verify_weights,
        dry_run: run.dry_run,
        run_args: run.run_args(),
    }
}

fn node_for(harness: &Harness, name: &str) -> Node {
    Node {
        name: name.into(),
        fingerprint: harness.agent.key.public().fingerprint(),
        public_key: harness.agent.key.public().to_hex(),
        address: harness.address.clone(),
    }
}

fn relative_from(base: &Path, target: &Path) -> PathBuf {
    let base_components: Vec<Component<'_>> = base.components().collect();
    let target_components: Vec<Component<'_>> = target.components().collect();
    let shared = base_components
        .iter()
        .zip(&target_components)
        .take_while(|(a, b)| a == b)
        .count();
    let mut relative = PathBuf::new();
    for _ in shared..base_components.len() {
        relative.push("..");
    }
    for component in &target_components[shared..] {
        relative.push(component.as_os_str());
    }
    relative
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].as_str())
}

fn assert_clean_absolute(path: &Path) {
    assert!(path.is_absolute(), "{}", path.display());
    assert!(
        !path
            .components()
            .any(|component| matches!(component, Component::ParentDir)),
        "canonical path must not contain `..`: {}",
        path.display()
    );
}

#[test]
fn single_host_repository_launch_reaches_rank_start() {
    let scratch = tempfile::tempdir().unwrap();
    let marker = scratch.path().join("rank0.args");
    let zero = real_harness_with_script(81, &recorder_script(&marker), None);
    let record = {
        let mut session = pair_accept_first(&zero);
        session.request(frame::STATUS, &json!({})).unwrap();
        record(&zero.controller)
    };

    let (core_dir, profile_path, publisher) = build_signed_repository_core(
        scratch.path(),
        "single-repo-core",
        "owner/offline",
        1,
        0x31,
        None,
    );
    let expected_primary = install_repository_entry(
        &zero.agent.core_cache,
        &core_dir,
        &publisher,
        "owner/offline",
        "gb10",
        1,
    );
    assert!(expected_primary.is_file());
    assert_clean_absolute(&zero.agent.core_cache);

    let orbit = Orbit {
        controllers: Some(record),
        node: vec![node_for(&zero, "zero")],
        cluster: Default::default(),
        group: Vec::new(),
    };
    let mut controller = Controller::new(
        Key::from_seed(&[81; 32]).unwrap(),
        orbit,
        scratch.path().join("orbit.toml"),
    );
    let options = parse_orbit_run_options(
        "owner/offline",
        &profile_path,
        &publisher,
        &scratch.path().join("trust.toml"),
        &[],
    );
    controller
        .run(Some("owner/offline"), None, options)
        .unwrap();

    let lines = wait_for_marker(&marker);
    assert_eq!(
        lines[0],
        "CUDA_VISIBLE_DEVICES=GPU-aaaaaaaa-0000-0000-0000-000000000000"
    );
    let argv = &lines[1..];
    assert_eq!(argv[0], "run");
    assert_eq!(argv[1], expected_primary.to_str().unwrap());
    assert_eq!(
        flag_value(argv, "--core-cache"),
        Some(zero.agent.core_cache.to_str().unwrap())
    );
    assert_eq!(flag_value(argv, "--tensor-parallel"), Some("1"));
    assert_eq!(flag_value(argv, "--gpus"), Some("0"));
    assert!(Path::new(flag_value(argv, "--publisher-keys").expect("publisher keys")).is_file());
    assert_eq!(
        flag_value(argv, "--dangerously-approve-key"),
        Some(publisher.fingerprint().as_str())
    );
    assert_eq!(
        flag_value(argv, "--dangerously-accept-publisher"),
        Some("owner")
    );

    let group = wait_for_group_exit(&zero, "offline");
    assert_eq!(group["rank"], 0);
    assert_eq!(group["exit"], 0);
}

#[test]
fn multi_host_repository_launch_reaches_every_rank_start() {
    let scratch = tempfile::tempdir().unwrap();
    let marker0 = scratch.path().join("rank0.args");
    let marker1 = scratch.path().join("rank1.args");
    let zero = real_harness_with_script(82, &recorder_script(&marker0), None);
    let one = Harness {
        controller: Key::from_seed(&[82; 32]).unwrap(),
        ..real_harness_with_script(83, &recorder_script(&marker1), None)
    };
    let record = {
        let mut session = pair_accept_first(&zero);
        session.request(frame::STATUS, &json!({})).unwrap();
        pair_accept_first(&one);
        record(&zero.controller)
    };

    let (core_dir, profile_path, publisher) = build_signed_repository_core(
        scratch.path(),
        "multi-repo-core",
        "owner/cluster",
        2,
        0x42,
        Some("repo-mh-export"),
    );
    let expected_primary = install_repository_entry(
        &zero.agent.core_cache,
        &core_dir,
        &publisher,
        "owner/cluster",
        "gb10",
        2,
    );
    assert!(expected_primary.is_file());

    let orbit = Orbit {
        controllers: Some(record),
        node: vec![node_for(&zero, "zero"), node_for(&one, "one")],
        cluster: Default::default(),
        group: Vec::new(),
    };
    let mut controller = Controller::new(
        Key::from_seed(&[82; 32]).unwrap(),
        orbit,
        scratch.path().join("orbit.toml"),
    );
    let options = parse_orbit_run_options(
        "owner/cluster",
        &profile_path,
        &publisher,
        &scratch.path().join("trust.toml"),
        &[],
    );
    controller
        .run(Some("owner/cluster"), None, options)
        .unwrap();

    let lines0 = wait_for_marker(&marker0);
    let lines1 = wait_for_marker(&marker1);
    assert_eq!(
        lines0[0],
        "CUDA_VISIBLE_DEVICES=GPU-aaaaaaaa-0000-0000-0000-000000000000"
    );
    assert_eq!(
        lines1[0],
        "CUDA_VISIBLE_DEVICES=GPU-aaaaaaaa-0000-0000-0000-000000000000"
    );
    let argv0 = &lines0[1..];
    let argv1 = &lines1[1..];

    assert_eq!(argv0[0], "run");
    assert_eq!(argv0[1], expected_primary.to_str().unwrap());
    assert_eq!(
        flag_value(argv0, "--core-cache"),
        Some(zero.agent.core_cache.to_str().unwrap())
    );
    assert_eq!(flag_value(argv0, "--rank"), Some("0"));
    assert_eq!(flag_value(argv0, "--tensor-parallel"), Some("2"));
    assert_eq!(flag_value(argv0, "--gpus"), Some("0"));
    assert_eq!(
        flag_value(argv0, "--dangerously-approve-key"),
        Some(publisher.fingerprint().as_str())
    );
    assert_eq!(
        flag_value(argv0, "--dangerously-accept-publisher"),
        Some("owner")
    );
    let rendezvous0 = flag_value(argv0, "--rendezvous").expect("rank 0 rendezvous");
    assert!(rendezvous0.starts_with("0.0.0.0:"), "{rendezvous0}");

    // In Orbit multi-host serving launches, peer ranks (`rank > 0` without
    // prestaging) intentionally omit a positional core path and receive their
    // shard from rank 0 over `--rendezvous` into their `--core-cache`.
    assert_eq!(argv1[0], "run");
    assert_eq!(argv1[1], "--core-cache");
    assert_eq!(
        flag_value(argv1, "--core-cache"),
        Some(one.agent.core_cache.to_str().unwrap())
    );
    assert_eq!(flag_value(argv1, "--rank"), Some("1"));
    assert_eq!(flag_value(argv1, "--tensor-parallel"), Some("2"));
    assert_eq!(flag_value(argv1, "--gpus"), Some("0"));
    assert_eq!(
        flag_value(argv1, "--dangerously-approve-key"),
        Some(publisher.fingerprint().as_str())
    );
    assert_eq!(
        flag_value(argv1, "--dangerously-accept-publisher"),
        Some("owner")
    );
    let rendezvous1 = flag_value(argv1, "--rendezvous").expect("rank 1 rendezvous");
    assert!(rendezvous1.ends_with(&rendezvous0["0.0.0.0".len()..]));

    let group0 = wait_for_group_exit(&zero, "cluster");
    let group1 = wait_for_group_exit(&one, "cluster");
    assert_eq!(group0["rank"], 0);
    assert_eq!(group0["exit"], 0);
    assert_eq!(group1["rank"], 1);
    assert_eq!(group1["exit"], 0);
}

#[test]
fn symlinked_core_cache_repository_launch_reaches_rank_start() {
    let scratch = tempfile::tempdir().unwrap();
    let real_cache = scratch.path().join("real-core-cache");
    fs::create_dir_all(&real_cache).unwrap();
    let link_cache = scratch.path().join("linked-core-cache");
    symlink(&real_cache, &link_cache).unwrap();

    let marker = scratch.path().join("symlink-rank0.args");
    let zero = real_harness_with_script(86, &recorder_script(&marker), Some(link_cache));
    let canonical_cache = fs::canonicalize(&real_cache).unwrap();
    assert_eq!(zero.agent.core_cache, canonical_cache);

    let record = {
        let mut session = pair_accept_first(&zero);
        session.request(frame::STATUS, &json!({})).unwrap();
        record(&zero.controller)
    };
    let (core_dir, profile_path, publisher) = build_signed_repository_core(
        scratch.path(),
        "symlink-repo-core",
        "owner/symlinked",
        1,
        0x61,
        None,
    );
    let expected_primary = install_repository_entry(
        &zero.agent.core_cache,
        &core_dir,
        &publisher,
        "owner/symlinked",
        "gb10",
        1,
    );

    let orbit = Orbit {
        controllers: Some(record),
        node: vec![node_for(&zero, "zero")],
        cluster: Default::default(),
        group: Vec::new(),
    };
    let mut controller = Controller::new(
        Key::from_seed(&[86; 32]).unwrap(),
        orbit,
        scratch.path().join("orbit.toml"),
    );
    let options = parse_orbit_run_options(
        "owner/symlinked",
        &profile_path,
        &publisher,
        &scratch.path().join("trust.toml"),
        &[],
    );
    controller
        .run(Some("owner/symlinked"), None, options)
        .unwrap();

    let lines = wait_for_marker(&marker);
    let argv = &lines[1..];
    assert_eq!(argv[0], "run");
    assert_eq!(argv[1], expected_primary.to_str().unwrap());
    assert!(
        Path::new(&argv[1]).starts_with(&canonical_cache),
        "core primary {} and --core-cache {} must share the canonical root",
        argv[1],
        canonical_cache.display()
    );
    assert_eq!(
        flag_value(argv, "--core-cache"),
        Some(canonical_cache.to_str().unwrap())
    );
    let group = wait_for_group_exit(&zero, "symlinked");
    assert_eq!(group["exit"], 0);
}

#[test]
fn relative_core_cache_normalizes_for_download_and_stat() {
    let scratch = tempfile::tempdir().unwrap();
    let abs_cache = scratch.path().join("relative-core-cache");
    fs::create_dir_all(&abs_cache).unwrap();
    let rel_cache = relative_from(&std::env::current_dir().unwrap(), &abs_cache);
    assert!(!rel_cache.is_absolute(), "{rel_cache:?}");

    let agent = Agent::with_fakes(
        AgentDir::new(scratch.path().join("agent")),
        scratch.path().join("aux-cache"),
        Box::new(|_, _, _, _, _, _| Ok(None)),
        Box::new(|| Ok(fake_gpus())),
    )
    .unwrap()
    .with_core_cache(rel_cache)
    .unwrap();
    agent.dir.set_accept_first().unwrap();
    assert_clean_absolute(&agent.core_cache);
    assert_eq!(agent.core_cache, fs::canonicalize(&abs_cache).unwrap());

    // Relative default `cache` passed to `Agent::with_fakes` must also canonicalize
    // `core_cache` through `init_core_cache()`.
    let abs_aux = scratch.path().join("relative-aux-cache");
    fs::create_dir_all(&abs_aux).unwrap();
    let rel_aux = relative_from(&std::env::current_dir().unwrap(), &abs_aux);
    assert!(!rel_aux.is_absolute(), "{rel_aux:?}");
    let default_cache_agent = Agent::with_fakes(
        AgentDir::new(scratch.path().join("rel-agent")),
        rel_aux,
        Box::new(|_, _, _, _, _, _| Ok(None)),
        Box::new(|| Ok(fake_gpus())),
    )
    .unwrap();
    assert_clean_absolute(&default_cache_agent.core_cache);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let agent = Arc::new(agent);
    {
        let agent = agent.clone();
        thread::spawn(move || super::agent::serve_on(listener, agent));
    }
    let controller_key = Key::from_seed(&[84; 32]).unwrap();
    let (core_dir, _profile_path, publisher) = build_signed_repository_core(
        scratch.path(),
        "rel-cache-core",
        "owner/relative",
        1,
        0x54,
        None,
    );
    let expected_primary = install_repository_entry(
        &agent.core_cache,
        &core_dir,
        &publisher,
        "owner/relative",
        "gb10",
        1,
    );

    let mut session = Session::connect(&address, &controller_key).unwrap();
    exchange_hello(
        &mut session,
        &super::agent::tests::controller_hello(&controller_key),
    )
    .unwrap();
    session
        .request(
            frame::PAIR,
            &json!({"controllers": record(&controller_key)}),
        )
        .unwrap();
    let request = serde_json::to_value(DownloadRequest {
        source: "owner/relative".into(),
        options: crate::cli::HubOptions {
            revision: Some("gb10".into()),
            offline: true,
            ..Default::default()
        },
        access_token: None,
        profiles: vec![publisher],
    })
    .unwrap();
    let reply: Value =
        serde_json::from_slice(&session.request(frame::DOWNLOAD, &request).unwrap()).unwrap();
    let returned = Path::new(reply["path"].as_str().unwrap());
    assert_clean_absolute(returned);
    assert_eq!(returned, expected_primary.as_path());
    let stat: Value = serde_json::from_slice(
        &session
            .request(frame::STAT, &json!({"path": reply["path"]}))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(stat["size"], fs::metadata(&expected_primary).unwrap().len());
    let companions = stat["companions"].as_array().expect("companions array");
    assert!(!companions.is_empty(), "{stat}");
}

#[test]
fn controller_rejects_relative_and_parent_traversal_download_replies() {
    let scratch = tempfile::tempdir().unwrap();
    let controller_key = Key::from_seed(&[84; 32]).unwrap();
    let (_core_dir, profile_path, publisher) = build_signed_repository_core(
        scratch.path(),
        "mock-repo-core",
        "owner/relative",
        1,
        0x55,
        None,
    );

    for bad_path in [
        "relative/model.safetensors",
        "/tmp/../etc/model.safetensors",
    ] {
        let mock_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        mock_listener.set_nonblocking(true).unwrap();
        let mock_addr = mock_listener.local_addr().unwrap().to_string();
        let server_key = Key::from_seed(&[85; 32]).unwrap();
        let mock_pub = server_key.public();
        let reply_path = bad_path.to_owned();
        let server = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(10);
            let mut served_download = false;
            while !served_download {
                assert!(
                    Instant::now() < deadline,
                    "mock server timed out waiting for DOWNLOAD"
                );
                let stream = match mock_listener.accept() {
                    Ok((stream, _)) => {
                        stream.set_nonblocking(false).unwrap();
                        stream
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(error) => panic!("mock accept failed: {error}"),
                };
                let mut session = Session::accept(stream, &server_key).unwrap();
                let hello = super::agent::Hello {
                    version: PROTOCOL_VERSION,
                    kind: "node".into(),
                    name: "mock".into(),
                    public_key: server_key.public().to_hex(),
                    controllers_revision: 1,
                    free_bytes: 1 << 40,
                    executable: Some("/bin/true".into()),
                    download_progress: false,
                };
                exchange_hello(&mut session, &hello).unwrap();
                let (tag, len) = session.read_header().unwrap();
                let _ = session.read_body(len, 1 << 20).unwrap();
                match tag {
                    frame::STATUS => {
                        let body = json!({
                            "name": "mock",
                            "public_key": server_key.public().to_hex(),
                            "fingerprint": server_key.public().fingerprint(),
                            "version": PROTOCOL_VERSION,
                            "free_bytes": 1u64 << 40,
                            "controllers_revision": 1,
                            "group": null,
                            "groups": [],
                            "gpus": fake_gpus(),
                            "gpus_error": null,
                            "cores": [],
                        });
                        session.ok(body.to_string().as_bytes()).unwrap();
                    }
                    frame::DOWNLOAD => {
                        session
                            .ok(json!({"path": reply_path}).to_string().as_bytes())
                            .unwrap();
                        served_download = true;
                    }
                    other => {
                        session
                            .error(&format!("unexpected frame tag {other}"))
                            .unwrap();
                    }
                }
            }
        });

        let orbit = Orbit {
            controllers: Some(record(&controller_key)),
            node: vec![Node {
                name: "mock".into(),
                fingerprint: mock_pub.fingerprint(),
                public_key: mock_pub.to_hex(),
                address: mock_addr,
            }],
            cluster: Default::default(),
            group: Vec::new(),
        };
        let mut controller = Controller::new(
            Key::from_seed(&[84; 32]).unwrap(),
            orbit,
            scratch.path().join("mock-orbit.toml"),
        );
        let options = parse_orbit_run_options(
            "owner/relative",
            &profile_path,
            &publisher,
            &scratch.path().join("mock-trust.toml"),
            &["--nodes", "mock"],
        );
        let error = controller
            .run(Some("owner/relative"), None, options)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("mock: DOWNLOAD reply path must be a clean absolute path"),
            "{bad_path}: {error}"
        );
        server.join().unwrap();
    }
}
