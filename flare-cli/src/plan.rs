/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preview local serving policy using signed metadata and the launcher's isolated GPU probe.

mod display;
mod settings;
use crate::{cli::Run, config::Configuration, environment, trust};
use flare_helios::{
    core::cache::Entry,
    engram::Storage,
    runtime_core::{
        CapabilitySelection, DeviceMemoryClass,
        plan::{CacheEstimate, DeploymentDecision, MemoryEstimate, SpeculationPlan},
        policy::{self, GpuTopology, SettingSource},
    },
    startup::StartupProgress,
};
use serde::Serialize;
use settings::{PrefixCache, Source, Sources};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MULTI_HOST: &str = "for multi-host placement use `flare orbit run CORE --dry-run`";

#[derive(Serialize)]
struct Plan {
    model: String,
    source: Source,
    setting_sources: Sources,
    deployment_candidates: Vec<DeploymentDecision>,
    placement: &'static str,
    visible_gpu_count: usize,
    used_nvlink_clique: Option<bool>,
    prefix_cache: PrefixCache,
    effective_sleep_level: Option<u8>,
    prefill_chunk_tokens: u64,
    embedding_table_storage: &'static str,
    requested_mtp_draft_tokens: Option<usize>,
    served_model_name: Option<String>,
    deployment: Option<String>,
    mode: Option<&'static str>,
    selection_summary: Option<String>,
    tensor_parallel: u32,
    ranks: Vec<Rank>,
    host_ram_bytes: Option<flare_helios::runtime_core::MemorySnapshot>,
    max_sequence_tokens: u64,
    prepared_concurrency: Option<u64>,
    requested_concurrency: Option<usize>,
    memory_limit: Option<String>,
    pool_vram: Option<String>,
    pool_ram: Option<String>,
    kv_cache_limit: String,
    kv_cache_extend: String,
    scheduler_policy: String,
    bind: std::net::SocketAddr,
    sleep_on_idle_seconds: Option<u64>,
    sleep_on_idle_level: String,
    wake_on_request: bool,
    estimates: Option<Estimates>,
}

#[derive(Serialize)]
struct Rank {
    gpu: i32,
    architecture: [i32; 2],
    integrated: bool,
    memory_class: DeviceMemoryClass,
    free_bytes: u64,
    total_bytes: u64,
    fixed_device_bytes: u64,
    fixed_mapped_host_bytes: Option<u64>,
    occupied_limit_bytes: Option<u64>,
    estimated_cache_and_pool_bytes: Option<u64>,
}

#[derive(Serialize)]
struct Estimates {
    concurrency: u64,
    concurrency_reason: Option<String>,
    memory: MemoryEstimate,
    cache: CacheEstimate,
    speculation: Option<SpeculationPlan>,
    physical_page_tokens: u64,
    logical_page_tokens: u64,
    kv_ceiling_tokens: Option<u64>,
    kv_extent_tokens: Option<u64>,
    preferred_kv_tokens: Option<u64>,
    draft_pages_per_request: u64,
    host_kv_floor_tokens: Option<u64>,
    effective_kv_extension: &'static str,
    embedding_resident_scales: Option<bool>,
    embedding_prefetch: Option<bool>,
    embedding_defer_row_cache: Option<bool>,
    effective_kv_limit: Option<String>,
    minimum_kv_tokens: u64,
    host_kv_tokens: u64,
    device_kv_tokens: u64,
    embedding_storage: Option<&'static str>,
    embedding_cache_bytes: Option<u64>,
}

pub fn run(
    mut args: Run,
    config: &Configuration,
    json: bool,
    matches: &clap::ArgMatches,
) -> Result<()> {
    if !args.gpus.is_empty() {
        environment::configure(&args.gpus)?;
    }
    let mut progress = StartupProgress::silent();
    let (root, _, lease) =
        crate::resolve_core_path(&args, crate::CoreSource::Installed, &mut progress)?;
    crate::apply_catalog_config(&root, &mut args, config, &mut progress)?;
    let (selection, _, topology) = trust::build_capability_selection(&args);
    let plan = resolve(
        args,
        config,
        matches,
        &root,
        lease.as_ref(),
        selection,
        topology.as_ref(),
    )?;
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        print!("{plan}");
    }
    Ok(())
}

fn resolve(
    mut args: Run,
    config: &Configuration,
    matches: &clap::ArgMatches,
    root: &Path,
    lease: Option<&Entry>,
    selection: CapabilitySelection,
    topology: Option<&GpuTopology>,
) -> Result<Plan> {
    let explicit = !args.gpus.is_empty();
    let pinned = args.deployment.is_some();
    let review = trust::review_selection(
        root,
        &args,
        args.deployment.as_deref(),
        (!pinned).then(|| selection.clone()),
    )?;
    let core = review.core();
    let identity = core.identity()?;
    if identity.cluster.is_some() {
        return Err(MULTI_HOST.into());
    }
    if args.verify_weights {
        core.verify_stored_data()?;
    }
    let profile = core.serving_profile()?;
    let contract = profile.contract;
    let names: Vec<_> = std::iter::once(contract.model_id.as_str())
        .chain(contract.served_names.iter().map(String::as_str))
        .collect();
    config
        .apply_model(
            &mut args.serving,
            Some(&mut args.server.served_model_name),
            &names,
        )
        .map_err(|e| e.to_string())?;
    profile.validate_parameters(&args.core_parameter_defaults())?;
    let cap = profile.deployment.as_ref();
    if selection.devices.is_empty() {
        return Err("no visible GPU capabilities for planning. Use `flare inspect CORE` for prepared limits".into());
    }
    let setting_sources = settings::sources(&args, config, matches);
    let mut used_nvlink_clique = None;
    let placement = if !explicit {
        // Pinned deployments skip topology selection in the launcher.
        let placement = crate::select_core_gpus(
            &args,
            &profile.ranks,
            false,
            cap,
            if pinned { None } else { topology },
        )?;
        used_nvlink_clique = placement.used_nvlink_clique;
        args.serving.gpus = placement.gpus;
        if pinned || topology.is_none_or(|t| t.gpus.is_empty()) {
            "rank order"
        } else {
            "automatic"
        }
    } else {
        "explicit GPU order"
    };
    // With an explicit mask the probe returns devices in rank order. Automatic placement
    // instead indexes the full visible list and may skip incompatible display GPUs.
    let devices = args
        .gpus
        .iter()
        .enumerate()
        .map(|(rank, &gpu)| {
            selection
                .devices
                .get(if explicit { rank } else { gpu as usize })
                .copied()
                .ok_or_else(|| format!("GPU {gpu} is absent from the capability probe"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let options = args.load_options();
    let estimate = profile.estimate(&devices, selection.host_ram.unwrap_or_default(), &options)?;
    let unified_budget = policy::ServingMemoryBudget::for_unified_host(
        options.memory_limit,
        devices.iter().map(|d| (d.memory_class, d.memory)),
    );
    let ranks = devices
        .iter()
        .enumerate()
        .map(|(i, d)| Rank {
            gpu: args.gpus[i],
            architecture: d.architecture,
            integrated: d.is_unified(),
            memory_class: d.memory_class,
            free_bytes: d.memory.free,
            total_bytes: d.memory.total,
            fixed_device_bytes: cap.map_or(profile.ranks[i].device_bytes, |c| {
                c.ranks[i].fixed_device_bytes
            }),
            fixed_mapped_host_bytes: cap.map(|c| c.ranks[i].fixed_mapped_host_bytes),
            occupied_limit_bytes: if d.is_unified() {
                unified_budget.and_then(|(_, _, budget)| budget.occupied)
            } else {
                policy::ServingMemoryBudget::for_device(
                    options.memory_limit,
                    d.memory_class,
                    d.memory.total,
                )
                .occupied
            },
            estimated_cache_and_pool_bytes: estimate.as_ref().map(|e| e.cache_and_pool_bytes[i]),
        })
        .collect();
    let estimates = estimate.zip(cap).map(|(e, c)| Estimates {
        concurrency: e.concurrency,
        concurrency_reason: e.concurrency_reason,
        memory: e.memory,
        cache: e.cache,
        speculation: e.speculation,
        physical_page_tokens: c.page_tokens,
        logical_page_tokens: c.logical_page_tokens,
        kv_ceiling_tokens: e
            .kv_ceiling_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        kv_extent_tokens: e
            .kv_extent_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        preferred_kv_tokens: e.preferred_kv_tokens,
        draft_pages_per_request: e.draft_pages_per_request,
        host_kv_floor_tokens: e
            .host_kv_floor_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        effective_kv_extension: match e.host_kv_pages {
            _ if c.page_tokens == 0 => "no KV cache",
            _ if devices.iter().any(flare_helios::runtime_core::DeviceCapability::is_unified) => {
                "off (unified memory)"
            }
            0 => "off",
            _ => "host RAM if VMM is supported",
        },
        embedding_resident_scales: e.embedding.map(|p| p.resident_scales),
        embedding_prefetch: e.embedding.map(|p| p.prefetch_enabled),
        embedding_defer_row_cache: e.embedding.map(|p| p.defer_row_cache),
        effective_kv_limit: e.kv_limit,
        host_kv_tokens: e.host_kv_pages.saturating_mul(c.logical_page_tokens),
        minimum_kv_tokens: e.minimum_kv_pages.saturating_mul(c.logical_page_tokens),
        device_kv_tokens: e.device_kv_pages.saturating_mul(c.logical_page_tokens),
        embedding_storage: e.embedding.map(|p| match p.storage {
            Storage::Ram => "ram",
            Storage::Disk => "disk",
        }),
        embedding_cache_bytes: e.embedding.map(|p| p.cache_bytes),
    });
    let source = |configured, set| match (configured, set) {
        (_, false) => SettingSource::Default,
        (true, _) => SettingSource::Config,
        _ => SettingSource::Cli,
    };
    let idle = args.server.sleep_on_idle.filter(|d| !d.is_zero());
    let wake = (args.server.wake_on_request || args.server.no_wake_on_request)
        .then_some(args.server.wake_on_request);
    let sleep = policy::resolve_sleep_wake(
        idle,
        source(args.server.sleep_on_idle_from_config, idle.is_some()),
        wake,
        source(args.server.wake_on_request_from_config, wake.is_some()),
        contract
            .model_contract
            .as_ref()
            .is_some_and(flare_helios::core::schema::is_diffusion_only_contract),
    )?;
    let default_level = flare_helios::execution::SleepLevel::for_memory_topology(
        devices
            .iter()
            .any(flare_helios::runtime_core::DeviceCapability::is_unified),
    );
    let sleep_level = args.server.sleep_on_idle_level.unwrap_or_default();
    Ok(Plan {
        source: Source::read(&args, lease, &review.disclosure.publisher),
        setting_sources,
        deployment_candidates: profile.candidates.to_vec(),
        placement,
        used_nvlink_clique,
        visible_gpu_count: selection.devices.len(),
        prefix_cache: PrefixCache::from(&options),
        effective_sleep_level: idle.map(|_| sleep_level.resolve(default_level).as_u8()),
        prefill_chunk_tokens: contract.prefill_chunk_size,
        embedding_table_storage: args.embedding_table_storage.map_or("auto", |v| v.as_str()),
        requested_mtp_draft_tokens: options.mtp_draft_tokens,
        model: contract.model_id.clone(),
        deployment: core.deployment_id().map(str::to_owned),
        mode: cap.map(|c| c.mode_label()),
        selection_summary: review
            .selected_deployment
            .as_ref()
            .map(|s| s.summary.clone()),
        tensor_parallel: identity.tensor_parallel,
        ranks,
        host_ram_bytes: selection.host_ram,
        max_sequence_tokens: contract.max_sequence_tokens,
        prepared_concurrency: cap.map(|c| c.max_active).or(contract.max_active),
        requested_concurrency: options.max_concurrency,
        memory_limit: options.memory_limit.map(|m| m.to_string()),
        pool_vram: options.pool_vram_limit.map(|m| m.to_string()),
        pool_ram: options.pool_ram_limit.map(|m| m.to_string()),
        kv_cache_limit: options.kv_cache_limit.to_string(),
        kv_cache_extend: options.kv_cache_extend.to_string(),
        bind: args.bind_address(),
        served_model_name: args.server.served_model_name,
        scheduler_policy: args.server.scheduler_policy,
        sleep_on_idle_seconds: sleep.sleep_on_idle.map(|d| d.as_secs()),
        sleep_on_idle_level: sleep_level.to_string(),
        wake_on_request: sleep.wake_on_request,
        estimates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::{CommandFactory, FromArgMatches};
    use flare_helios::runtime_core::{DeviceCapability, MemorySnapshot, policy::VisibleGpu, wire};
    use std::path::PathBuf;

    fn configure_caches(
        deployment: &mut flare_helios::core::export::PublishDeployment,
        active: u64,
    ) {
        let contract = deployment.body.contract.as_mut().unwrap();
        contract.max_active = Some(active);
        contract.max_sequence_tokens = 32768;
        contract.page_tokens = 64;
        for (name, capacity, maximum, address) in [
            ("state", wire::Capacity::StateRows, 5, 0x100000000),
            ("kv", wire::Capacity::KvPages, 8192, 0x200000000),
        ] {
            deployment.ranks[0].body.allocations.push(
                flare_helios::core::schema::wire::Allocation {
                    name: name.into(),
                    alignment: 65536,
                    address: Some(address),
                    sizing: Some(wire::Sizing {
                        capacity: capacity as i32,
                        unit_bytes: 65536,
                        maximum,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            );
        }
    }

    fn signed_core(dir: &Path) -> (PathBuf, PathBuf) {
        let (root, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "test-tp1", "sm120", "org/test", |req| {
                configure_caches(&mut req.deployments[0], 8);
            });
        (root, profile)
    }

    fn arguments(
        dir: &Path,
        core: &Path,
        profile: &Path,
        config: &Configuration,
        flags: &[&str],
    ) -> (Run, clap::ArgMatches) {
        let store = dir.join("trust.toml");
        let cache = dir.join("cache");
        let mut matches = Cli::command()
            .try_get_matches_from(
                [
                    "flare",
                    "plan",
                    core.to_str().unwrap(),
                    "--json",
                    "--offline",
                    "--publisher-keys",
                    profile.to_str().unwrap(),
                    "--trust-store",
                    store.to_str().unwrap(),
                    "--core-cache",
                    cache.to_str().unwrap(),
                ]
                .into_iter()
                .chain(flags.iter().copied()),
            )
            .unwrap();
        let mut cli = Cli::from_arg_matches(&matches).unwrap();
        config.apply(&mut cli, &matches, dir).unwrap();
        let Command::Plan(plan) = cli.command else {
            panic!("expected a plan")
        };
        assert!(plan.json);
        (plan.into_run(), matches.remove_subcommand().unwrap().1)
    }

    fn device(architecture: [i32; 2], integrated: bool) -> DeviceCapability {
        DeviceCapability {
            architecture,
            memory_class: if integrated {
                DeviceMemoryClass::UnifiedDedicated
            } else {
                DeviceMemoryClass::Discrete
            },
            memory: MemorySnapshot {
                free: 12 << 30,
                total: 16 << 30,
            },
            multi_processor_count: None,
            host_numa_node: None,
        }
    }

    fn plan(
        (mut args, matches): (Run, clap::ArgMatches),
        config: &Configuration,
        devices: Vec<DeviceCapability>,
    ) -> Result<Plan> {
        let mut progress = StartupProgress::silent();
        let (root, _, lease) =
            crate::resolve_core_path(&args, crate::CoreSource::Installed, &mut progress)?;
        crate::apply_catalog_config(&root, &mut args, config, &mut progress)?;
        let topology = GpuTopology {
            gpus: devices
                .iter()
                .enumerate()
                .map(|(i, d)| VisibleGpu {
                    ordinal: i as i32,
                    architecture: d.architecture,
                    memory_class: d.memory_class,
                    platform: None,
                    free_bytes: d.memory.free,
                    total_bytes: d.memory.total,
                })
                .collect(),
            nvlink_pairs: vec![],
        };
        let selection = CapabilitySelection {
            devices,
            host_ram: Some(MemorySnapshot {
                free: 16 << 30,
                total: 32 << 30,
            }),
            options: args.load_options(),
        };
        resolve(
            args,
            config,
            &matches,
            &root,
            lease.as_ref(),
            selection,
            Some(&topology),
        )
    }

    #[test]
    fn preview_uses_signed_geometry_and_config_without_writing_trust_or_exposing_credentials() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::parse(
            r#"
            [server]
            port = 9000
            api_key = "private-value"
            sleep_on_idle = "5m"
            scheduler_policy = "throughput"
            [memory]
            limit = "10G"
            kv_cache_limit = "memory"
            [models.orbit-offline]
            max_concurrency = 3
        "#,
        )
        .unwrap();
        let args = arguments(
            dir,
            &core,
            &profile,
            &config,
            &["--kv-cache-limit", "context", "--port", "8010"],
        );
        let report = plan(
            args,
            &config,
            vec![device([8, 6], false), device([12, 0], false)],
        )
        .unwrap();
        assert!(report.to_string().contains("GPU 1 · SM120"));
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["deployment"], "test-tp1");
        assert_eq!(value["placement"], "automatic");
        assert_eq!(value["visible_gpu_count"], 2);
        assert_eq!(value["used_nvlink_clique"], serde_json::Value::Null);
        assert_eq!(value["setting_sources"]["memory_limit"], "config");
        assert_eq!(value["setting_sources"]["max_concurrency"], "config");
        assert_eq!(value["setting_sources"]["port"], "cli");
        assert_eq!(value["setting_sources"]["kv_cache_limit"], "cli");
        assert_eq!(value["effective_sleep_level"], 1);
        assert_eq!(value["prefix_cache"]["enabled"], false);
        assert_eq!(value["estimates"]["cache"]["execution_rows"], 4);
        assert_eq!(
            value["estimates"]["cache"]["ranks"][0]["kv_bytes"],
            32 << 20
        );
        assert_eq!(value["estimates"]["memory"]["host_kv_bytes"], 0);
        assert_eq!(value["ranks"][0]["gpu"], 1);
        assert_eq!(value["ranks"][0]["occupied_limit_bytes"], 10u64 << 30);
        assert_eq!(value["estimates"]["memory"]["device_headroom_bytes"], 0);
        assert_eq!(value["requested_concurrency"], 3);
        assert_eq!(value["estimates"]["concurrency"], 3);
        assert_eq!(value["estimates"]["device_kv_tokens"], 32768);
        assert_eq!(value["memory_limit"], "10GiB");
        assert_eq!(value["bind"], "127.0.0.1:8010");
        assert_eq!(value["scheduler_policy"], "throughput");
        assert_eq!(value["sleep_on_idle_seconds"], 300);
        assert_eq!(value["wake_on_request"], true);
        assert!(!value.to_string().contains("private-value"));
        assert!(!dir.join("trust.toml").exists());
        assert!(!dir.join("cache").exists());
    }

    #[test]
    fn preview_rejects_a_signed_text_core_without_cache_allocations() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) = crate::hub::tests::signed_payload_fixture(dir);
        let config = Configuration::default();
        let args = arguments(dir, &core, &profile, &config, &[]);
        let error = plan(args, &config, vec![device([12, 0], false)])
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("continuation-row and KV-page allocations"),
            "{error}"
        );
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn requested_concurrency_filters_the_signed_deployment_catalog() {
        use flare_helios::core::export::{PublishDeployment, PublishRank};
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "single", "sm120", "org/test", |request| {
                configure_caches(&mut request.deployments[0], 1);
                let single = &request.deployments[0];
                let mut body = single.body.clone();
                body.deployment_id = "batch".into();
                body.contract.as_mut().unwrap().max_active = Some(4);
                let rank = &single.ranks[0];
                let mut rank_body = rank.body.clone();
                rank_body.deployment_id = body.deployment_id.clone();
                let mut payloads = rank.payloads.clone();
                payloads[0].relative = "weights/batch.safetensors".into();
                request.deployments.push(PublishDeployment {
                    body,
                    ranks: vec![PublishRank {
                        body: rank_body,
                        payloads,
                        resources: rank.resources.clone(),
                    }],
                    payloads: vec![],
                });
            });
        let config = Configuration::default();
        let args = arguments(dir, &core, &profile, &config, &["--max-concurrency", "2"]);
        let selected = plan(args, &config, vec![device([12, 0], false)]).unwrap();
        assert_eq!(selected.deployment.as_deref(), Some("batch"));
        assert!(selected.to_string().contains("filtered single"));
        assert_eq!(selected.deployment_candidates.len(), 2);
        assert!(
            selected
                .deployment_candidates
                .iter()
                .any(|c| c.deployment == "single"
                    && c.outcome == "filtered"
                    && c.reason.contains("max_active"))
        );
        assert!(
            selected
                .deployment_candidates
                .iter()
                .any(|c| c.deployment == "batch" && c.outcome == "selected")
        );
        let args = arguments(dir, &core, &profile, &config, &["--deployment", "single"]);
        let pinned = plan(args, &config, vec![device([12, 0], false)]).unwrap();
        assert_eq!(pinned.deployment.as_deref(), Some("single"));
        assert_eq!(pinned.estimates.unwrap().concurrency, 1);
    }

    #[test]
    fn cached_version_stays_pinned_without_changing_the_default() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, publisher, commit) = crate::hub::tests::signed_payload_fixture(dir);
        let cache = dir.join("cache");
        let (store, first) = crate::tests::install_fixture(&core, &publisher, &cache, "first");
        let (_, second) = crate::tests::install_fixture(&core, &publisher, &cache, "second");
        let model = flare_helios::core::cache::model_key("owner/offline").unwrap();
        let entry = store.entry(&model, &first).unwrap();
        let metadata = flare_helios::core::reader::Metadata::open(&core).unwrap();
        let selector = serde_json::json!(["huggingface", "owner/offline", commit, null, []]);
        store
            .publish_source_ref(
                &selector.to_string(),
                &commit,
                &entry,
                *flare_helios::core::PayloadId::of(&metadata.envelope).as_bytes(),
            )
            .unwrap();
        let config = Configuration::default();
        let pinned = format!("owner/offline@{first}");
        let (mut args, _) = arguments(dir, Path::new(&pinned), &profile, &config, &[]);
        args.serving.hub.offline = false;
        args.serving.hub.token_file = Some(dir.join("missing-token"));
        let mut progress = StartupProgress::silent();
        let (root, _, lease) =
            crate::resolve_core_path(&args, crate::CoreSource::Installed, &mut progress).unwrap();
        assert_eq!(lease.unwrap().id(), first);
        assert_eq!(root, entry.directory().canonicalize().unwrap());
        let origin = serde_json::json!([
            "huggingface",
            "owner/offline",
            "gb10",
            "model.safetensors",
            [1]
        ]);
        store
            .publish_entry_source(
                &origin.to_string(),
                &commit,
                &entry,
                *flare_helios::core::PayloadId::of(&metadata.envelope).as_bytes(),
            )
            .unwrap();
        let source = Source::read(&args, Some(&entry), "owner");
        assert_eq!(source.version.as_deref(), Some(first.as_str()));
        assert_eq!(source.revision.as_deref(), Some("gb10"));
        assert_eq!(source.commit.as_deref(), Some(commit.as_str()));
        assert_eq!(source.cached_tp_sizes, vec![1]);
        let cached = crate::hub::cached(&format!("owner/offline@{commit}"), &args).unwrap();
        assert_eq!(cached.id(), first);
        assert_eq!(store.resolve(&model).unwrap().unwrap().id(), second);
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn prefix_cache_details_exclude_paths_and_preserve_explicit_defaults() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::parse("[prefix_cache]\nbackground_batch_bytes='8M'").unwrap();
        let (args, matches) = arguments(
            dir,
            &core,
            &profile,
            &config,
            &[
                "--prefix-cache-disk",
                "/private/cache",
                "--prefix-cache-disk-limit",
                "1G",
                "--prefix-cache-drain-on-shutdown=0.5s",
                "--kv-cache-limit",
                "auto",
            ],
        );
        let sources = settings::sources(&args, &config, &matches);
        assert_eq!(sources["kv_cache_limit"], "cli");
        assert_eq!(sources["prefix_cache_background_batch_bytes"], "config");
        let prefix = PrefixCache::from(&args.load_options());
        assert!(prefix.enabled && prefix.disk);
        assert_eq!(prefix.disk_limit_bytes, Some(1 << 30));
        assert_eq!(prefix.drain_on_shutdown, "0.5s");
        assert_eq!(prefix.background_batch_bytes, 8 << 20);
        assert!(
            !serde_json::to_string(&prefix)
                .unwrap()
                .contains("/private/cache")
        );
    }

    #[test]
    fn planning_rejects_launch_and_trust_options_at_parse_time() {
        for flag in [
            "--hosts",
            "--roce-switch-only",
            "--roce-ring",
            "--roce-chain",
            "--roce-proxy",
            "--roce-hairpin",
            "--rank",
            "--rendezvous",
            "--agents-file",
            "--controller-key",
            "--transfer-streams",
            "--stage-only",
            "--prestaged",
            "--api-key-file",
            "--video-dir",
            "--audio-voices-dir",
            "--no-advertise",
            "--bypass-performance-check",
            "--no-scheduler-cost-cache",
            "--dangerously-approve-key",
            "--dangerously-accept-publisher",
        ] {
            let err = Cli::command()
                .try_get_matches_from(["flare", "plan", "core", flag])
                .unwrap_err();
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag}: {err}"
            );
        }
    }

    #[test]
    fn auto_concurrency_steps_down_but_explicit_limits_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::default();
        let preview = |flags: &[&str]| {
            plan(
                arguments(dir, &core, &profile, &config, flags),
                &config,
                vec![device([12, 0], true)],
            )
        };
        let report = preview(&["--gpus", "3", "--sleep-on-idle", "60s"]).unwrap();
        assert_eq!(report.ranks[0].gpu, 3);
        assert_eq!(report.memory_limit, None);
        assert_eq!(report.ranks[0].occupied_limit_bytes, None);
        let fractional = preview(&["--memory-limit", "0.5"]).unwrap();
        assert_eq!(fractional.ranks[0].occupied_limit_bytes, Some(8 << 30));
        let memory = fractional.estimates.unwrap().memory;
        assert_eq!(memory.device_headroom_bytes, 0);
        assert_eq!(memory.host_reserve_bytes, 0);
        assert_eq!(report.placement, "explicit GPU order");
        assert_eq!(report.effective_sleep_level, Some(2));
        let estimates = report.estimates.unwrap();
        assert_eq!(estimates.concurrency, 4);
        assert!(estimates.concurrency_reason.is_some());
        assert!(estimates.memory.host_reserve_bytes > 0);
        assert!(estimates.memory.device_headroom_bytes > 0);
        let reserved = preview(&["--memory-limit=-1G"]).unwrap();
        assert_eq!(reserved.ranks[0].occupied_limit_bytes, None);
        let memory = reserved.estimates.unwrap().memory;
        assert_eq!(memory.device_headroom_bytes, 1 << 30);
        assert_eq!(memory.host_reserve_bytes, 0);

        let shared_dev = DeviceCapability {
            memory_class: DeviceMemoryClass::UnifiedShared,
            ..device([12, 0], true)
        };
        let shared_auto = plan(
            arguments(dir, &core, &profile, &config, &[]),
            &config,
            vec![shared_dev],
        )
        .unwrap();
        assert_eq!(shared_auto.ranks[0].occupied_limit_bytes, Some(8 << 30));
        assert_eq!(shared_auto.ranks[0].memory_class, DeviceMemoryClass::UnifiedShared);
        let shared_est = shared_auto.estimates.unwrap();
        assert!(shared_est.memory.device_headroom_bytes > 0);
        assert!(shared_est.memory.host_reserve_bytes > 0);
        assert_eq!(shared_est.concurrency, 4);
        assert_eq!(shared_est.effective_kv_limit.as_deref(), Some("shared"));
        assert_eq!(shared_est.device_kv_tokens, 4 * 32768);
        let greedy = plan(
            arguments(dir, &core, &profile, &config, &["--memory-limit", "greedy"]),
            &config,
            vec![shared_dev],
        )
        .unwrap();
        assert_eq!(greedy.memory_limit.as_deref(), Some("greedy"));
        assert_eq!(greedy.ranks[0].occupied_limit_bytes, None);
        let greedy_est = greedy.estimates.unwrap();
        assert!(greedy_est.memory.device_headroom_bytes > 0);
        assert!(greedy_est.memory.host_reserve_bytes > 0);
        assert_eq!(greedy_est.effective_kv_limit.as_deref(), Some("memory"));
        assert_eq!(greedy_est.device_kv_tokens, 8192 * 64);
        assert_eq!(estimates.effective_kv_extension, "off (unified memory)");
        assert_eq!(estimates.effective_kv_limit.as_deref(), Some("memory"));
        assert_eq!(estimates.device_kv_tokens, 8192 * 64);
        let limited = preview(&["--kv-cache-limit", "128"])
            .unwrap()
            .estimates
            .unwrap();
        assert_eq!(limited.concurrency, 2);
        assert_eq!(limited.device_kv_tokens, 128);
        assert!(preview(&["--kv-cache-limit", "128", "--max-concurrency", "3"]).is_err());
        assert!(preview(&["--max-concurrency", "5"]).is_err());
        assert!(preview(&["--memory-limit", "1M"]).is_err());
        assert!(preview(&["--deployment", "missing"]).is_err());
        assert!(preview(&["--tensor-parallel", "2"]).is_err());
        assert!(preview(&["--core-parameter", "missing=1"]).is_err());
        let unverified = arguments(dir, &core, &profile, &config, &[]);
        std::fs::write(&profile, "[]").unwrap();
        assert!(plan(unverified, &config, vec![device([12, 0], false)]).is_err());
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn multi_rank_unified_preview_reports_shared_host_occupied_ceiling_across_ranks() {
        use flare_helios::core::export::PublishRank;
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "test-tp2", "sm121", "org/test", |req| {
                let dep = &mut req.deployments[0];
                dep.body.tensor_parallel = 2;
                dep.body.architecture = vec![12, 1];
                configure_caches(dep, 8);
                let mut rank1_body = dep.ranks[0].body.clone();
                rank1_body.rank = 1;
                let mut rank1_payloads = dep.ranks[0].payloads.clone();
                rank1_payloads[0].relative = "weights/rank1.safetensors".into();
                let resources = dep.ranks[0].resources.clone();
                dep.ranks.push(PublishRank {
                    body: rank1_body,
                    payloads: rank1_payloads,
                    resources,
                });
            });
        let config = Configuration::default();
        let shared_rank = |total_gib: u64, free_gib: u64| DeviceCapability {
            architecture: [12, 1],
            memory_class: DeviceMemoryClass::UnifiedShared,
            memory: MemorySnapshot {
                free: free_gib << 30,
                total: total_gib << 30,
            },
            multi_processor_count: None,
            host_numa_node: None,
        };
        let report = plan(
            arguments(dir, &core, &profile, &config, &[]),
            &config,
            vec![shared_rank(16, 12), shared_rank(14, 12)],
        )
        .unwrap();
        assert_eq!(report.ranks.len(), 2);
        assert_eq!(report.ranks[0].occupied_limit_bytes, Some(7 << 30));
        assert_eq!(report.ranks[1].occupied_limit_bytes, Some(7 << 30));
        assert!(report.to_string().contains("Rank 0"));
        assert!(report.to_string().contains("7.0 GiB cap"));
    }
}
