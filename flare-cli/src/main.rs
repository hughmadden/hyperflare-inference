/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Serve a prepared model core without a Python interpreter.

#[cfg(unix)]
mod agent_client;
mod cache_commands;
use flare::cache_support;
mod cli;
mod cluster;
mod config;
use flare::download_cache;
#[cfg(unix)]
mod core_cache;
#[cfg(unix)]
mod distribution;
mod doctor;
mod environment;
#[cfg(unix)]
mod fabric;
#[cfg(unix)]
mod fabric_transport;
mod hardware;
mod hub;
mod inspect;
#[cfg(unix)]
mod launch;
mod managed;
#[cfg(unix)]
mod orbit;
mod parallax;
mod plan;
mod release;
mod self_update;
mod trust;
#[cfg(windows)]
use flare::windows;

use std::{
    io::IsTerminal,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

use clap::{CommandFactory, FromArgMatches};
use flare_helios::{
    runtime_core::NativeModel,
    server::{Bootstrap, Server},
    startup::StartupProgress,
};

static STOP: AtomicBool = AtomicBool::new(false);
#[cfg(unix)]
extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

#[cfg(all(feature = "roce", not(target_os = "linux")))]
compile_error!("the roce feature requires Linux");

fn main() -> std::process::ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("Error: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

/// Target soft `RLIMIT_NOFILE` raised at CLI startup when the hard limit allows it.
/// Large TP directory cores and active serving connections exceed the common Unix 1024 default.
const STARTUP_OPEN_FILE_LIMIT: u64 = 65_536;

struct CommandUpdatePolicy {
    background_update: bool,
    non_run_swap_notice: bool,
}

fn command_update_policy(command: &cli::Command) -> CommandUpdatePolicy {
    match command {
        cli::Command::Run(run) => CommandUpdatePolicy {
            background_update: !run.hub.offline && run.rank.is_none(),
            // `Run` renders the `[    OK    ]` notice inside its own `StartupProgress::stderr()`.
            non_run_swap_notice: false,
        },
        cli::Command::Plan(plan) => CommandUpdatePolicy {
            background_update: !plan.load.hub.offline,
            non_run_swap_notice: !plan.json,
        },
        cli::Command::Inspect(inspect) => CommandUpdatePolicy {
            background_update: true,
            non_run_swap_notice: !inspect.json,
        },
        cli::Command::Doctor(doctor) => CommandUpdatePolicy {
            background_update: true,
            non_run_swap_notice: !doctor.json,
        },
        cli::Command::Parallax(parallax) => CommandUpdatePolicy {
            background_update: true,
            non_run_swap_notice: !parallax.json,
        },
        cli::Command::Models(args) => match &args.command {
            cli::CacheCommand::List(list) => CommandUpdatePolicy {
                background_update: !list.offline,
                non_run_swap_notice: !list.json,
            },
            cli::CacheCommand::Download(dl) => CommandUpdatePolicy {
                background_update: !dl.hub.offline,
                non_run_swap_notice: true,
            },
            cli::CacheCommand::Search(s) => CommandUpdatePolicy {
                background_update: true,
                non_run_swap_notice: !s.json,
            },
            cli::CacheCommand::Inspect(i) => CommandUpdatePolicy {
                background_update: true,
                non_run_swap_notice: !i.json,
            },
            cli::CacheCommand::Downloads(d) => CommandUpdatePolicy {
                background_update: true,
                non_run_swap_notice: !d.json,
            },
            cli::CacheCommand::Gc(g) => CommandUpdatePolicy {
                background_update: true,
                non_run_swap_notice: !g.json,
            },
            cli::CacheCommand::Select(_) | cli::CacheCommand::Remove(_) => CommandUpdatePolicy {
                background_update: true,
                non_run_swap_notice: true,
            },
        },
        cli::Command::Download(dl) => CommandUpdatePolicy {
            background_update: !dl.hub.offline,
            non_run_swap_notice: true,
        },
        cli::Command::Orbit(orbit) => CommandUpdatePolicy {
            background_update: match &orbit.command {
                cli::OrbitCommand::Run(run) => !run.serving.hub.offline,
                cli::OrbitCommand::Push(push) => !push.serving.hub.offline,
                _ => true,
            },
            non_run_swap_notice: true,
        },
        cli::Command::Trust { .. } => CommandUpdatePolicy {
            background_update: true,
            non_run_swap_notice: true,
        },
        cli::Command::Code { .. } => CommandUpdatePolicy {
            background_update: true,
            non_run_swap_notice: false,
        },
        cli::Command::Update(_)
        | cli::Command::Agent(_)
        | cli::Command::HardwareRevision { .. }
        | cli::Command::HardwarePlan { .. }
        | cli::Command::DeviceCapabilities { .. } => CommandUpdatePolicy {
            background_update: false,
            non_run_swap_notice: false,
        },
        #[cfg(unix)]
        cli::Command::CheckpointTransport { .. } => CommandUpdatePolicy {
            background_update: false,
            non_run_swap_notice: false,
        },
    }
}

fn run() -> Result<std::process::ExitCode, Box<dyn std::error::Error>> {
    flare_helios::raise_open_file_limit(STARTUP_OPEN_FILE_LIMIT);
    let matches = cli::Cli::command().get_matches();
    let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if let cli::Command::DeviceCapabilities { ordinals } = &parsed.command {
        let probed = hardware::probe_capabilities(ordinals);
        println!("{}", serde_json::to_string(&probed)?);
        return Ok(std::process::ExitCode::SUCCESS);
    }
    if let cli::Command::HardwarePlan { revision } = &parsed.command {
        let plan = hardware::probe_hub_plan(revision.as_deref())?;
        println!("{}", serde_json::to_string(&plan)?);
        return Ok(std::process::ExitCode::SUCCESS);
    }
    if let cli::Command::Code { args } = &mut parsed.command
        && let Some(override_path) = extract_code_config_override(args)?
    {
        if parsed.config.is_some() {
            return Err("`--config` was passed both before and after `code`".into());
        }
        parsed.config = Some(override_path);
    }
    let home = environment::home_directory()?;
    let config_path = parsed
        .config
        .as_deref()
        .map(|path| config::expand(&home, path))
        .unwrap_or_else(|| home.join(".config/flare/config.toml"));
    let configuration = config::Configuration::load(&config_path, parsed.config.is_some())
        .map_err(|error| error.to_string())?;
    configuration
        .apply(&mut parsed, &matches, &home)
        .map_err(|error| error.to_string())?;
    self_update::cleanup_stale_backups();
    let update_policy = command_update_policy(&parsed.command);
    let pending_swap_notice = if update_policy.non_run_swap_notice && std::io::stderr().is_terminal()
    {
        self_update::take_pending_swap_notice()
    } else {
        None
    };
    let is_run_command = matches!(&parsed.command, cli::Command::Run(_));
    if update_policy.background_update && !is_run_command {
        self_update::maybe_spawn_background_update(
            configuration.updates.auto,
            parsed.config.as_deref(),
        );
    }
    if update_policy.non_run_swap_notice
        && let Some(notice) = &pending_swap_notice
    {
        StartupProgress::stderr_rows()
            .ok("Updated Flare", format!("{} -> {}", notice.from, notice.to));
    }
    let mut args = match parsed.command {
        cli::Command::Run(args) => *args,
        cli::Command::Update(update_args) => {
            let options = self_update::UpdateOptions {
                version: update_args.version,
                check: update_args.check,
                force: update_args.force,
                background: update_args.background,
            };
            if options.background {
                let _ = self_update::run_update(&options, configuration.updates.auto);
                return Ok(std::process::ExitCode::SUCCESS);
            }
            match self_update::run_update(&options, configuration.updates.auto)
                .map_err(|e| e.to_string())?
            {
                self_update::UpdateOutcome::UpToDate { current, .. } => {
                    println!("Flare {current} is up to date.");
                }
                self_update::UpdateOutcome::UpdateAvailable {
                    current,
                    latest,
                    pinned,
                    force,
                } => {
                    let cmd = match (pinned, force) {
                        (true, true) => format!("flare update --version {latest} --force"),
                        (true, false) => format!("flare update --version {latest}"),
                        (false, true) => "flare update --force".to_owned(),
                        (false, false) => "flare update".to_owned(),
                    };
                    if force && current == latest {
                        println!("Reinstall requested: Flare {current} -> {latest} (run `{cmd}`).");
                    } else {
                        println!("Update available: Flare {current} -> {latest} (run `{cmd}`).");
                    }
                }
                self_update::UpdateOutcome::Updated { from, to } => {
                    println!("Updated Flare {from} -> {to}.");
                    self_update::maybe_print_orbit_agent_note(&home);
                }
                self_update::UpdateOutcome::SkippedNotEligible
                | self_update::UpdateOutcome::SkippedBusy => {}
            }
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Plan(plan) => {
            let json = plan.json;
            plan::run(plan.into_run(), &configuration, json, matches.subcommand_matches("plan").unwrap())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Download(args) => {
            hub::run_download(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Inspect(args) => {
            inspect::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Doctor(args) => {
            return Ok(if doctor::run(args, &configuration.roce_selection())? {
                std::process::ExitCode::SUCCESS
            } else {
                std::process::ExitCode::FAILURE
            });
        }
        cli::Command::Models(args) => {
            cache_commands::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Parallax(args) => {
            parallax::run(args)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::HardwareRevision { gpu_count } => {
            let devices: Vec<_> = (0..gpu_count).collect();
            environment::configure(&devices)?;
            println!("{}", hardware::detect(gpu_count as usize)?);
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::HardwarePlan { .. } => {
            return Err("hardware-plan must be dispatched before config load".into());
        }
        cli::Command::DeviceCapabilities { .. } => {
            return Err("device-capabilities must be dispatched before config load".into());
        }
        cli::Command::Code { args } => {
            #[cfg(target_os = "linux")]
            {
                let (server_url, api_key) = resolve_code_server_defaults(&configuration, &home)?;
                return Ok(flare_code::cli::run_for_flare_cli(
                    flare_code::cli::CliServerDefaults {
                        server_url,
                        api_key,
                        home_dir: Some(home),
                    },
                    &args,
                ));
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = args;
                return Err(
                    "`flare code` requires Linux with unprivileged user namespaces (overlayfs)"
                        .into(),
                );
            }
        }
        #[cfg(unix)]
        cli::Command::CheckpointTransport { socket } => {
            fabric_transport::run(&socket).map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        #[cfg(windows)]
        cli::Command::Agent(_) => {
            return Err("multi-host serving is not supported on Windows".into());
        }
        #[cfg(windows)]
        cli::Command::Orbit(_) => {
            return Err("orbit is not supported on Windows".into());
        }
        #[cfg(unix)]
        cli::Command::Agent(agent_args) => {
            match agent_args.command {
                None => orbit::agent::serve(
                    &agent_args.listen,
                    orbit::store::AgentDir::new(orbit::store::AgentDir::default_root()),
                    orbit::cache::default_root(),
                    agent_args
                        .core_cache
                        .unwrap_or_else(|| cache_support::default_core_root(&home)),
                    configuration
                        .hub_cache(&home)
                        .unwrap_or_else(|| cache_support::hub_cache_default(&home)),
                    configuration.roce_selection(),
                    configuration.preparation_checkout(&home),
                    !agent_args.no_mdns,
                ),
                Some(cli::AgentCommand::Install {
                    join_code,
                    accept_first,
                    listen,
                    core_cache,
                    no_mdns,
                }) => orbit::agent::install(
                    &listen,
                    join_code.as_deref(),
                    accept_first,
                    core_cache.as_deref(),
                    no_mdns,
                ),
                Some(cli::AgentCommand::Pair {
                    hosts,
                    code,
                    accept_mdns,
                    agents_file,
                    controller_key,
                }) => agent_client::Client::open(agents_file.as_deref(), controller_key.as_deref())
                    .and_then(|mut client| {
                        client.pair_with_options(&hosts, code.as_deref(), accept_mdns)
                    }),
                Some(cli::AgentCommand::Reset) => orbit::agent::reset(),
            }
            .map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        #[cfg(unix)]
        cli::Command::Orbit(orbit_args) => {
            let config_memory_limit = if matches!(orbit_args.command, cli::OrbitCommand::Update { .. }) {
                configuration.memory_limit().map_err(|e| e.to_string())?
            } else {
                None
            };
            orbit_command(
                orbit_args,
                matches.subcommand_matches("orbit").unwrap(),
                config_memory_limit,
            )
            .map_err(|e| e.to_string())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        cli::Command::Trust {
            command:
                cli::TrustCommand::Revoke {
                    fingerprint,
                    trust_store,
                },
        } => {
            trust::revoke(&fingerprint, trust_store.as_deref())?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
    };
    #[cfg(windows)]
    if args.rank.is_some()
        || args.rendezvous.is_some()
        || args.rendezvous_token_file.is_some()
        || !args.hosts.is_empty()
        || args.roce_ring
        || args.roce_chain
        || args.prestaged
    {
        return Err("multi-host serving is not supported on Windows".into());
    }
    #[cfg(unix)]
    if let (true, Some(path)) = (args.prestaged, args.core.as_ref()) {
        let primary = launch::primary_path(path);
        if !primary.is_file() {
            return Err("--prestaged requires an existing local core on every rank".into());
        }
        args.core = Some(primary);
    }
    let bind = args.bind_address();
    let qos_verifier = managed::prepare_run(&args, bind)?;
    let advertise = managed::effective_advertise(args.no_advertise, qos_verifier.as_ref());
    let cost_cache = !args.scheduler.no_scheduler_cost_cache;
    if args.rank.is_some_and(|rank| rank != 0) {
        args.serving.select_gpus(1);
    }
    if !args.gpus.is_empty() {
        environment::configure(&args.gpus)?;
    }
    let key = configuration
        .api_key_with_home(args.api_key_file.as_deref(), Some(&home))
        .map_err(|error| error.to_string())?;
    let admin_key_file_env = std::env::var_os("FLARE_ADMIN_API_KEY_FILE").map(std::path::PathBuf::from);
    let admin_key_file = args
        .admin_api_key_file
        .as_deref()
        .or(admin_key_file_env.as_deref());
    let admin_key = configuration
        .admin_api_key_with_home(admin_key_file, Some(&home))
        .map_err(|error| error.to_string())?;
    let owner_header = args
        .owner_header
        .clone()
        .or_else(|| configuration.server.owner_header.clone());
    let enable_grpc_continuations = args.enable_grpc_continuations
        || configuration.server.enable_grpc_continuations.unwrap_or(false);
    let core_parameter_defaults = args.core_parameter_defaults();
    let mut progress = StartupProgress::stderr();
    // Claim the one-shot swap notice after fallible setup (such as API key loading)
    // and before spawning the background updater so neither a startup error nor
    // lock contention with the child hides or defers the notice.
    if let Some(notice) = self_update::take_pending_swap_notice() {
        progress.ok("Updated Flare", format!("{} -> {}", notice.from, notice.to));
    }
    if update_policy.background_update {
        self_update::maybe_spawn_background_update(
            configuration.updates.auto,
            parsed.config.as_deref(),
        );
    }
    #[cfg(unix)]
    let mut launched = None;
    #[cfg(unix)]
    let _lease: Option<flare_helios::core::cache::Entry>;
    #[cfg(unix)]
    let (authorized, mut membership) = if args.rank.is_some_and(|rank| rank != 0) {
        if !args.hosts.is_empty() {
            return Err("--hosts applies only to rank zero".into());
        }
        if args.rendezvous_token_file.is_none() {
            eprintln!(
                "warning: multi-host serving rendezvous is unauthenticated; pass --rendezvous-token-file or launch via Orbit"
            );
        }
        let received = distribution::peer(&mut args, &mut progress).map_err(|e| e.to_string())?;
        configuration
            .apply_model(&mut args.serving, None, &received.authorized.model_names()?)
            .map_err(|error| error.to_string())?;
        _lease = received.lease;
        (received.authorized, Some(received.membership))
    } else {
        let (root, authorized, publisher, lease, rank0_capability, probed_topology) =
            load_core_with_config(&mut args, &configuration, &mut progress)?;
        if let Some(expected_hex) = args.expected_envelope.as_deref() {
            let expected = cli::parse_expected_envelope(expected_hex)?;
            if authorized.envelope_digest() != expected {
                return Err("loaded core signed envelope differs from --expected-envelope".into());
            }
        }
        validate_core_parameter_defaults(&authorized, &core_parameter_defaults)?;
        validate_model_aliases(&authorized, &args.model_alias)?;
        configuration
            .apply_model(
                &mut args.serving,
                Some(&mut args.server.served_model_name),
                &authorized.model_names()?,
            )
            .map_err(|error| error.to_string())?;
        configure_core_devices(&mut args, &authorized, probed_topology.as_ref(), &mut progress)?;
        _lease = lease;
        if let Some((world, _)) = flare_helios::runtime_core::core_cluster(&authorized) {
            if args.hosts.is_empty() && args.rank.is_none() && args.rendezvous.is_none() {
                if let Some((cluster_name, rank_order, peer_hosts)) =
                    auto_orbit_cluster_for_world(world)?
                {
                    match cluster_name {
                        Some(name) => eprintln!(
                            "Using saved orbit cluster '{name}': {}",
                            rank_order.join(" -> ")
                        ),
                        None => eprintln!(
                            "Using paired orbit nodes: {}",
                            rank_order.join(" -> ")
                        ),
                    }
                    args.hosts = peer_hosts;
                }
            }
            if !args.stage_only {
                cluster::require_transport()?;
                let explicit_shape =
                    args.roce_ring || args.roce_chain || args.roce_proxy || args.roce_hairpin;
                if !explicit_shape
                    && flare_helios::runtime_core::core_requires_closed_ring_proxy(&authorized)
                {
                    args.roce_ring = true;
                    args.roce_proxy = true;
                }
                let shape =
                    cluster::Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy);
                shape
                    .validate_serving_world(world)
                    .map_err(|e| e.to_string())?;
                shape
                    .validate_serving_collectives(
                        flare_helios::runtime_core::core_requires_closed_ring_proxy(&authorized),
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        if !args.hosts.is_empty() {
            validate_hosts_and_token_file(&args)?;
            launched = Some(
                launch::Peers::start(&mut args, &authorized, &publisher, &root)
                    .map_err(|e| e.to_string())?,
            );
        }
        let (authorized, membership) = match (
            flare_helios::runtime_core::core_cluster(&authorized),
            args.rendezvous.as_ref(),
        ) {
            (Some(_), Some(_)) => {
                args.rank = Some(0);
                let token = if let Some(peers) = launched.as_ref() {
                    peers.rendezvous_token().copied()
                } else {
                    match args.rendezvous_token_file.as_deref() {
                        Some(path) => Some(
                            distribution::load_rendezvous_token(path)
                                .map_err(|e| e.to_string())?,
                        ),
                        None => {
                            eprintln!(
                                "warning: multi-host serving rendezvous is unauthenticated; pass --rendezvous-token-file or launch via Orbit"
                            );
                            None
                        }
                    }
                };
                let (authorized, membership, effective_shape) = distribution::root(
                    authorized,
                    &publisher,
                    &root,
                    &args,
                    &progress,
                    rank0_capability,
                    token.as_ref(),
                )
                .map_err(|e| e.to_string())?;
                apply_resolved_roce_shape(&mut args, effective_shape);
                (authorized, Some(membership))
            }
            (Some(_), None) => {
                return Err("a multi-host core requires --rendezvous HOST:PORT or --hosts".into());
            }
            (None, Some(_)) => {
                return Err("--rendezvous applies only to a multi-host core".into());
            }
            (None, None) => {
                if args.roce_ring || args.roce_chain {
                    return Err(
                        "--roce-ring and --roce-chain require a multi-host core".into(),
                    );
                }
                validate_single_host_flags(&args)?;
                (authorized, None)
            }
        };
        (authorized, membership)
    };
    #[cfg(windows)]
    let (authorized, _lease): (
        flare_helios::runtime_core::AuthorizedCore,
        Option<flare_helios::core::cache::Entry>,
    ) = {
        let (_, authorized, _, lease, _, probed_topology) =
            load_core_with_config(&mut args, &configuration, &mut progress)?;
        if let Some(expected_hex) = args.expected_envelope.as_deref() {
            let expected = cli::parse_expected_envelope(expected_hex)?;
            if authorized.envelope_digest() != expected {
                return Err("loaded core signed envelope differs from --expected-envelope".into());
            }
        }
        validate_core_parameter_defaults(&authorized, &core_parameter_defaults)?;
        validate_model_aliases(&authorized, &args.model_alias)?;
        configuration
            .apply_model(
                &mut args.serving,
                Some(&mut args.server.served_model_name),
                &authorized.model_names()?,
            )
            .map_err(|error| error.to_string())?;
        configure_core_devices(&mut args, &authorized, probed_topology.as_ref(), &mut progress)?;
        (authorized, lease)
    };
    #[cfg(windows)]
    let mut membership: Option<cluster::Membership> = None;
    if args.stage_only {
        #[cfg(unix)]
        if let Some(peers) = launched {
            peers.finish().map_err(|e| e.to_string())?;
        }
        return Ok(std::process::ExitCode::SUCCESS);
    }
    if membership.is_some() {
        cluster::require_transport()?;
    }
    let options = args.load_options();
    let local_devices: Vec<i32> = (0..args.gpus.len() as i32).collect();
    let bypass_performance_check = args.bypass_performance_check;
    let routing = cluster::Routing {
        shape: cluster::Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy),
        links: cluster::Links::from_switch_only(args.serving.roce_switch_only),
        roce: args.serving.roce.clone(),
    };
    let rendezvous = args.rendezvous;
    // SAFETY: The trusted core owners remain live until every rank drains.
    let owner = unsafe {
        struct LocalAgreement {
            bypass_performance_check: bool,
        }
        impl flare_helios::runtime_core::CacheAgreement for LocalAgreement {
            fn caches(&mut self, local: (u64, u64)) -> flare_helios::Result<(u64, u64)> {
                Ok(local)
            }

            fn after_gpu_init(&mut self, pci_bus_ids: &[String]) -> flare_helios::Result<()> {
                if !self.bypass_performance_check && pci_bus_ids.len() > 1 {
                    doctor::check_pcie_tp_after_gpu_init(pci_bus_ids)
                        .map_err(flare_helios::Error::from)?;
                }
                Ok(())
            }
        }
        let mut local = LocalAgreement {
            bypass_performance_check,
        };
        let agreement: &mut dyn flare_helios::runtime_core::CacheAgreement =
            match membership.as_mut() {
                Some(membership) => membership,
                None => &mut local,
            };
        NativeModel::load_agreeing(authorized, &local_devices, &options, &progress, agreement)?
    };
    let cluster = match (owner.cluster().cloned(), membership, rendezvous) {
        (Some(cluster), Some(membership), Some(address)) => Some((cluster, membership, address)),
        (None, None, None) => None,
        _ => return Err("the core's cluster differs from the rank that joined".into()),
    };
    let cluster = match cluster {
        Some((cluster, cluster::Membership::Peer(stream), address)) => {
            if cluster.rank != 0 && qos_verifier.is_some() {
                return Err("signed QoS verifier options apply only to rank zero".into());
            }
            serve_peer(owner, &cluster, stream, &address, progress, routing)?;
            return Ok(std::process::ExitCode::SUCCESS);
        }
        Some((cluster, cluster::Membership::Zero(streams), _)) => Some((cluster, streams)),
        None => None,
    };
    let phase = progress.phase("Read model configuration", None);
    let mut config = owner.server_config().clone();
    config["bind"] = bind.to_string().into();
    config["scheduler_policy"] = args.server.scheduler_policy.into();
    if let Some(fraction) = configuration.server.scheduler_checkpoint_extra_work_fraction {
        config["scheduler_checkpoint_extra_work_fraction"] = fraction.into();
    }
    if let Some(alpha) = &configuration.server.mtp_adaptive_verification_alpha {
        config["mtp_adaptive_verification_alpha"] = alpha.to_json_value();
    }
    if let Some(idle) = args.server.sleep_on_idle.filter(|d| !d.is_zero()) {
        config["sleep_on_idle_seconds"] = idle.as_secs().into();
        if args.server.sleep_on_idle_from_config {
            config["sleep_on_idle_from_config"] = true.into();
        }
    }
    if let Some(level) = args.server.sleep_on_idle_level {
        config["sleep_on_idle_level"] = level.to_string().into();
    }
    if args.server.wake_on_request {
        config["wake_on_request"] = true.into();
        if args.server.wake_on_request_from_config {
            config["wake_on_request_from_config"] = true.into();
        }
    } else if args.server.no_wake_on_request {
        config["wake_on_request"] = false.into();
        if args.server.wake_on_request_from_config {
            config["wake_on_request_from_config"] = true.into();
        }
    }
    if let Some(name) = args.server.served_model_name {
        config["served_names"] = serde_json::json!([name]);
    }
    if !core_parameter_defaults.is_empty() {
        config["core_parameter_defaults"] = serde_json::json!(core_parameter_defaults);
    }
    if !args.model_alias.is_empty() {
        config["model_aliases"] = serde_json::json!(
            args.model_alias
                .iter()
                .map(|alias| {
                    let mut entry = serde_json::json!({
                        "name": alias.name,
                        "core_parameters": alias.core_parameters,
                    });
                    if !alias.allowed_core_parameters.is_empty() {
                        entry["allowed_core_parameters"] =
                            serde_json::json!(alias.allowed_core_parameters);
                    }
                    entry
                })
                .collect::<Vec<_>>()
        );
    }
    if let Some(admin_bind) = args.admin_bind {
        config["admin_bind"] = admin_bind.to_string().into();
    }
    if let Some(dir) = &args.lora_dir {
        config["lora_dir"] = dir.to_string_lossy().into_owned().into();
    }
    if !args.lora_overlay.is_empty() {
        config["lora_overlays"] = serde_json::json!(
            args.lora_overlay
                .iter()
                .map(|overlay| {
                    let mut entry = serde_json::json!({
                        "name": overlay.name,
                        "path": overlay.path.to_string_lossy(),
                        "scale": overlay.scale,
                    });
                    if let Some(slot) = overlay.slot {
                        entry["slot"] = slot.into();
                    }
                    if let Some(alias) = &overlay.alias {
                        entry["alias"] = alias.clone().into();
                    }
                    if let Some(uncensored) = &overlay.uncensored_alias {
                        entry["uncensored_alias"] = uncensored.clone().into();
                    }
                    if !overlay.allowed_scales.is_empty() {
                        entry["allowed_scales"] = serde_json::json!(overlay.allowed_scales);
                    }
                    entry
                })
                .collect::<Vec<_>>()
        );
    }
    config["api_key"] = key.into();
    if !args.allow_origin.is_empty() {
        config["allowed_origins"] = serde_json::json!(args.allow_origin);
    }
    if !admin_key.is_empty() {
        config["admin_api_key"] = admin_key.into();
    }
    if let Some(header) = owner_header.filter(|h| !h.trim().is_empty()) {
        config["owner_header"] = header.into();
    }
    config["enable_grpc_continuations"] = enable_grpc_continuations.into();
    config["thinking_token_budget"] = serde_json::json!(configuration.thinking_token_budget());
    config["thinking_loop_guard"] = args.thinking_loop_guard.as_cli_str().into();
    if !args.alias_thinking_loop_guard.is_empty() {
        let map: std::collections::BTreeMap<&str, &str> = args
            .alias_thinking_loop_guard
            .iter()
            .map(|(alias, mode)| (alias.as_str(), mode.as_cli_str()))
            .collect();
        config["alias_thinking_loop_guards"] = serde_json::json!(map);
    }
    config["lora_span_decode_skip"] = args.lora_span_decode_skip.into();
    if let Some(dir) = &args.video_dir {
        config["video_dir"] = dir.to_string_lossy().into_owned().into();
    }
    if let Some(dir) = &args.audio_voices_dir {
        config["audio_voices_dir"] = dir.to_string_lossy().into_owned().into();
    }
    phase.finish(config["model_id"].as_str().unwrap_or_default());
    serve(
        owner,
        config,
        progress,
        cluster,
        routing,
        advertise,
        cost_cache,
        qos_verifier,
    )?;
    #[cfg(unix)]
    if let Some(peers) = launched {
        peers.finish().map_err(|e| e.to_string())?;
    }
    Ok(std::process::ExitCode::SUCCESS)
}

fn validate_core_parameter_defaults(
    authorized: &flare_helios::runtime_core::AuthorizedCore,
    overrides: &std::collections::BTreeMap<String, f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    if overrides.is_empty() {
        return Ok(());
    }
    let mut declared = authorized
        .core_parameters()
        .map_err(|error| error.to_string())?;
    flare_helios::model::contract::apply_core_parameter_defaults(&mut declared, overrides)
        .map_err(|error| error.to_string())?;
    Ok(())
}

fn validate_model_aliases(
    authorized: &flare_helios::runtime_core::AuthorizedCore,
    aliases: &[flare_helios::server::ModelAlias],
) -> Result<(), Box<dyn std::error::Error>> {
    if aliases.is_empty() {
        return Ok(());
    }
    let declared = authorized
        .core_parameters()
        .map_err(|error| error.to_string())?;
    flare_helios::server::validate_model_aliases_against_declarations(&declared, aliases)
        .map_err(|error| error.to_string())?;
    Ok(())
}

#[cfg(unix)]
fn apply_resolved_roce_shape(args: &mut cli::Run, shape: cluster::Shape) {
    let (ring, chain, proxy, hairpin) = shape.to_flags();
    args.roce_ring = ring;
    args.roce_chain = chain;
    args.roce_proxy = proxy;
    args.roce_hairpin = hairpin;
}

#[cfg(unix)]
fn auto_orbit_cluster_for_world(
    world: usize,
) -> Result<Option<(Option<String>, Vec<String>, Vec<String>)>, Box<dyn std::error::Error>> {
    let orbit_path = orbit::store::Orbit::default_path();
    if !orbit_path.is_file() {
        return Ok(None);
    }
    let stored = orbit::store::Orbit::load(&orbit_path).map_err(|e| e.to_string())?;
    let clusters: Vec<flare_helios::runtime_core::policy::SavedCluster> = stored
        .cluster
        .iter()
        .map(
            |(name, cluster)| flare_helios::runtime_core::policy::SavedCluster {
                name: name.clone(),
                nodes: cluster.nodes.clone(),
            },
        )
        .collect();
    let paired_nodes: Vec<String> = stored.node.iter().map(|n| n.name.clone()).collect();
    let local_hostname = orbit::hostname();
    let local_names = vec![local_hostname.clone()];
    match flare_helios::runtime_core::policy::select_auto_orbit_peers(
        world,
        &local_names,
        &clusters,
        &paired_nodes,
    ) {
        Ok((cluster_name, peer_hosts)) if !peer_hosts.is_empty() => {
            let mut rank_order = Vec::with_capacity(peer_hosts.len() + 1);
            rank_order.push(local_hostname);
            rank_order.extend(peer_hosts.iter().cloned());
            Ok(Some((cluster_name, rank_order, peer_hosts)))
        }
        Ok(_) => Ok(None),
        Err(msg) if msg.contains("multiple saved Orbit clusters") => Err(msg.into()),
        Err(_) => Ok(None),
    }
}

#[derive(Debug)]
struct GpuPlacement {
    gpus: Vec<i32>,
    used_nvlink_clique: Option<bool>,
}

impl From<flare_helios::runtime_core::policy::GpuDeploymentSelection> for GpuPlacement {
    fn from(selected: flare_helios::runtime_core::policy::GpuDeploymentSelection) -> Self {
        Self {
            used_nvlink_clique: (selected.gpus.len() > 1).then_some(selected.used_nvlink_clique),
            gpus: selected.gpus,
        }
    }
}

fn resolve_core_gpus(
    topology: Option<&flare_helios::runtime_core::policy::GpuTopology>,
    candidate: Option<flare_helios::runtime_core::policy::DeploymentCandidate>,
    memory_limit: Option<flare_helios::runtime_core::MemoryLimit>,
    local_ranks: usize,
) -> Result<GpuPlacement, Box<dyn std::error::Error>> {
    use flare_helios::runtime_core::policy::{PlacementError, select_deployment_and_gpus};

    let Some((topology, candidate)) = topology.filter(|t| !t.gpus.is_empty()).zip(candidate) else {
        return Ok(GpuPlacement {
            gpus: (0..local_ranks as i32).collect(),
            used_nvlink_clique: None,
        });
    };
    match select_deployment_and_gpus(
        topology,
        std::slice::from_ref(&candidate),
        None,
        None,
        None,
        memory_limit,
    ) {
        Ok(selection) => Ok(selection.into()),
        Err(
            err @ (PlacementError::NoCompatibleGpu { .. }
            | PlacementError::InsufficientCompatibleGpus { .. }
            | PlacementError::BusyCompatibleGpu { .. }),
        ) => Err(err.to_string().into()),
        Err(err @ PlacementError::Infeasible { .. }) => {
            // Fall back only when at least one compatible GPU lacks NVML/CUDA total-memory
            // info, while still filtering out GPUs known to have insufficient VRAM and preserving
            // NVLink pair affinity and `--memory-limit` / busy-GPU checks.
            let missing_memory_info = topology
                .gpus
                .iter()
                .any(|g| g.architecture == candidate.architecture && g.total_bytes == 0);
            if !missing_memory_info {
                return Err(err.to_string().into());
            }
            const UNKNOWN_GPU_BYTES: u64 = 1u64 << 60;
            let mut remap = vec![None; topology.gpus.len()];
            let mut fallback_gpus = Vec::new();
            for (orig_idx, gpu) in topology.gpus.iter().enumerate() {
                if gpu.architecture == candidate.architecture
                    && (gpu.total_bytes == 0 || gpu.total_bytes >= candidate.min_per_gpu_bytes)
                {
                    remap[orig_idx] = Some(fallback_gpus.len());
                    let mut adjusted = gpu.clone();
                    if adjusted.total_bytes == 0 {
                        adjusted.total_bytes = UNKNOWN_GPU_BYTES;
                        adjusted.free_bytes = UNKNOWN_GPU_BYTES;
                    }
                    fallback_gpus.push(adjusted);
                }
            }
            if fallback_gpus.len() < local_ranks {
                return Err(err.to_string().into());
            }
            let fallback_nvlink_pairs: Vec<(usize, usize)> = topology
                .nvlink_pairs
                .iter()
                .filter_map(|&(a, b)| Some((remap.get(a).copied()??, remap.get(b).copied()??)))
                .collect();
            let fallback_topology = flare_helios::runtime_core::policy::GpuTopology {
                gpus: fallback_gpus,
                nvlink_pairs: fallback_nvlink_pairs,
            };
            match select_deployment_and_gpus(
                &fallback_topology,
                std::slice::from_ref(&candidate),
                None,
                None,
                None,
                memory_limit,
            ) {
                Ok(selection) => Ok(selection.into()),
                Err(busy @ PlacementError::BusyCompatibleGpu { .. }) => Err(busy.to_string().into()),
                Err(_) => Err(err.to_string().into()),
            }
        }
    }
}

fn placement_min_per_gpu_bytes(
    caps: &flare_helios::runtime_core::DeploymentCapabilities,
    load_options: &flare_helios::runtime_core::LoadOptions,
    memory_class: flare_helios::runtime_core::DeviceMemoryClass,
    host_snap: flare_helios::runtime_core::MemorySnapshot,
    fallback_fixed_bytes: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    // Match `DeploymentCapabilities::check_feasibility`: when `--max-concurrency` is omitted,
    // the loader fits automatic concurrency progressively against live memory, so placement
    // requires only the single-request footprint unless the operator requested an explicit
    // concurrency floor.
    let placement_options = if load_options.max_concurrency.is_none() && caps.max_active > 1 {
        flare_helios::runtime_core::LoadOptions {
            max_concurrency: Some(1),
            ..load_options.clone()
        }
    } else {
        load_options.clone()
    };
    let total_fixed_mapped_host: u64 = caps
        .ranks
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(r.fixed_mapped_host_bytes));
    caps.ranks
        .iter()
        .try_fold(fallback_fixed_bytes, |acc, rank| {
            caps.min_rank_device_bytes(
                rank,
                &placement_options,
                memory_class,
                caps.ranks.len(),
                total_fixed_mapped_host,
                host_snap,
            )
            .map(|bytes| acc.max(bytes))
        })
        .map_err(|err| err.to_string().into())
}

fn select_core_gpus(
    args: &cli::Run,
    needs: &[flare_helios::runtime_core::RankNeeds],
    is_cluster: bool,
    caps: Option<&flare_helios::runtime_core::DeploymentCapabilities>,
    probed_topology: Option<&flare_helios::runtime_core::policy::GpuTopology>,
) -> Result<GpuPlacement, Box<dyn std::error::Error>> {
    let local_ranks = if is_cluster { 1 } else { needs.len() };
    let candidate = if !is_cluster && !needs.is_empty() {
        let load_options = args.load_options();
        let fallback_fixed_bytes = needs.iter().map(|n| n.device_bytes).max().unwrap_or(0);
        let (resident, min_per_gpu_bytes) = match caps {
            Some(caps) => {
                let memory_class = probed_topology.map_or(
                    flare_helios::runtime_core::DeviceMemoryClass::Discrete,
                    |topo| {
                        flare_helios::runtime_core::policy::most_conservative_memory_class(
                            topo.gpus
                                .iter()
                                .filter(|g| g.architecture == caps.architecture)
                                .map(|g| g.memory_class),
                        )
                    },
                );
                let host_snap =
                    flare_helios::runtime_core::host_ram_bytes().unwrap_or_default();
                let min_bytes = placement_min_per_gpu_bytes(
                    caps,
                    &load_options,
                    memory_class,
                    host_snap,
                    fallback_fixed_bytes,
                )?;
                let is_resident = !caps.has_device_pool && !caps.has_async_transfers;
                (is_resident, min_bytes)
            }
            None => (true, fallback_fixed_bytes),
        };
        Some(flare_helios::runtime_core::policy::DeploymentCandidate {
            id: caps.map_or("default", |c| c.deployment_id.as_str()).to_owned(),
            tensor_parallel: needs.len() as u32,
            architecture: needs[0].architecture,
            resident,
            min_per_gpu_bytes,
        })
    } else {
        None
    };
    resolve_core_gpus(
        (!is_cluster).then_some(probed_topology).flatten(),
        candidate,
        args.load_options().memory_limit,
        local_ranks,
    )
}

fn configure_core_devices(
    args: &mut cli::Run,
    core: &flare_helios::runtime_core::AuthorizedCore,
    probed_topology: Option<&flare_helios::runtime_core::policy::GpuTopology>,
    progress: &mut StartupProgress,
) -> Result<(), Box<dyn std::error::Error>> {
    if args.gpus.is_empty() {
        let is_cluster = flare_helios::runtime_core::core_cluster(core).is_some();
        let needs = flare_helios::runtime_core::rank_needs(core);
        let caps = if is_cluster {
            None
        } else {
            core.deployment_capabilities()?
        };
        args.serving.gpus =
            select_core_gpus(args, &needs, is_cluster, caps.as_ref(), probed_topology)?.gpus;
        progress.with_animation_paused(|| environment::configure(&args.gpus))?;
    }
    Ok(())
}

fn local_core_lease(
    path: &std::path::Path,
    core_cache: Option<&std::path::Path>,
) -> Result<Option<flare_helios::core::cache::Entry>, String> {
    use flare_helios::core::cache::Root;

    let cache_root =
        crate::cache_support::model_root(core_cache).map_err(|error| error.to_string())?;
    let canonical_root = cache_root
        .canonicalize()
        .unwrap_or_else(|_| cache_root.clone());
    let canonical_path = path.canonicalize().map_err(|error| error.to_string())?;
    // Do not create or open the cache for unmanaged local paths.
    if !canonical_path.starts_with(&canonical_root) {
        return Ok(None);
    }
    Root::open(&cache_root)
        .map_err(|error| error.to_string())?
        .entry_for_path(&canonical_path)
        .map_err(|error| error.to_string())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoreSource {
    Installed,
    Refresh,
}

fn resolve_core_path(
    args: &cli::Run,
    source: CoreSource,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        Option<String>,
        Option<flare_helios::core::cache::Entry>,
    ),
    Box<dyn std::error::Error>,
> {
    let core = args.core.as_ref().ok_or("rank zero requires a core")?;
    let mut origin = None;
    let mut lease = None;
    let local =
        if crate::cache_support::explicit_core_path(core).map_err(|error| error.to_string())? {
            None
        } else {
            let cache_root = crate::cache_support::model_root(args.hub.core_cache.as_deref())
                .map_err(|error| error.to_string())?;
            let store = flare_helios::core::cache::Root::open(cache_root)?;
            crate::cache_support::local_model(&store, core)
                .map_err(|error| error.to_string())?
                .map(|(entry, pinned)| hub::refresh_model(&store, entry, pinned, args, source))
                .transpose()?
        };
    let path = if let Some((entry, repository)) = local {
        origin = repository;
        let directory = entry.directory().to_owned();
        lease = Some(entry);
        directory
    } else if hub::is_repository(core) {
        let text = core.to_str().ok_or("repository must be UTF-8")?;
        origin = Some(hub::repository(text)?.0.to_owned());
        let entry = match source {
            CoreSource::Installed => hub::cached(text, args)?,
            CoreSource::Refresh => hub::download(
                text,
                &args.hub,
                if !args.hosts.is_empty() {
                    args.hosts.len() + 1
                } else {
                    args.gpus.len()
                },
                &args.publisher_keys,
                args.trust_store.as_deref(),
                &[],
                progress,
            )?,
        };
        let directory = entry.directory().to_path_buf();
        lease = Some(entry);
        directory
    } else {
        if args.hub.revision.is_some()
            || args.hub.filename.is_some()
            || args.hub.cache_dir.is_some()
        {
            return Err(
                "download options apply to Hugging Face origins, not local core paths".into(),
            );
        }
        core.clone()
    };
    let root = path
        .canonicalize()
        .map_err(|e| format!("cannot access core {}: {e}", path.display()))?;
    if lease.is_none() {
        lease = local_core_lease(&root, args.hub.core_cache.as_deref())
            .map_err(|error| error.to_string())?;
    }
    Ok((root, origin, lease))
}

fn apply_catalog_config(
    root: &std::path::Path,
    args: &mut cli::Run,
    configuration: &config::Configuration,
    progress: &mut StartupProgress,
) -> Result<(), Box<dyn std::error::Error>> {
    let review_options = flare::trust::ReviewOptions {
        publisher_keys: args.publisher_keys.clone(),
        profiles: Vec::new(),
        hub: (&args.hub).into(),
        trust_store: args.trust_store.clone(),
        rank: args.rank.filter(|&rank| rank != 0 || args.prestaged),
        tensor_parallel: None,
        deployment_id: args.deployment.clone(),
        capability_selection: None,
    };
    if let Ok(names) = flare::trust::catalog_model_names(root, &review_options) {
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let had_gpus = !args.gpus.is_empty();
        configuration
            .apply_model(&mut args.serving, Some(&mut args.server.served_model_name), &refs)
            .map_err(|error| error.to_string())?;
        if !had_gpus && !args.gpus.is_empty() {
            progress.with_animation_paused(|| environment::configure(&args.gpus))?;
        }
    }
    Ok(())
}

fn load_core_with_config(
    args: &mut cli::Run,
    configuration: &config::Configuration,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        flare_helios::runtime_core::AuthorizedCore,
        flare_helios::runtime_core::Publisher,
        Option<flare_helios::core::cache::Entry>,
        flare_helios::runtime_core::RankCapability,
        Option<flare_helios::runtime_core::policy::GpuTopology>,
    ),
    Box<dyn std::error::Error>,
> {
    let (root, origin, lease) = resolve_core_path(args, CoreSource::Refresh, progress)?;
    apply_catalog_config(&root, args, configuration, progress)?;
    let (authorized, publisher, rank0_capability, probed_topology) =
        trust::load_for_run(&root, args, progress, origin.as_deref())?;
    Ok((
        root,
        authorized,
        publisher,
        lease,
        rank0_capability,
        probed_topology,
    ))
}

#[cfg_attr(not(test), allow(dead_code))]
fn load_core(
    args: &cli::Run,
    progress: &mut StartupProgress,
) -> Result<
    (
        std::path::PathBuf,
        flare_helios::runtime_core::AuthorizedCore,
        flare_helios::runtime_core::Publisher,
        Option<flare_helios::core::cache::Entry>,
    ),
    Box<dyn std::error::Error>,
> {
    let (root, origin, lease) = resolve_core_path(args, CoreSource::Refresh, progress)?;
    let (authorized, publisher, _, _) =
        trust::load_for_run(&root, args, progress, origin.as_deref())?;
    Ok((root, authorized, publisher, lease))
}

/// Run one `flare orbit` command as the controller on this machine.
#[cfg(unix)]
fn orbit_command(
    args: cli::OrbitArgs,
    matches: &clap::ArgMatches,
    config_memory_limit: Option<flare_helios::runtime_core::MemoryLimit>,
) -> Result<(), orbit::Failure> {
    let mut controller =
        orbit::controller::Controller::open(args.orbit_file.as_deref(), args.key_file.as_deref())?;
    match args.command {
        cli::OrbitCommand::Pair {
            hosts,
            code,
            accept_mdns,
        } => controller.pair_with_options(&hosts, code.as_deref(), accept_mdns),
        cli::OrbitCommand::Controllers {
            command: cli::ControllersCommand::Add { name, key },
        } => controller.controllers_add(&name, &key),
        cli::OrbitCommand::Controllers {
            command: cli::ControllersCommand::Remove { key },
        } => controller.controllers_remove(&key),
        cli::OrbitCommand::Status { cluster } => controller.status(cluster.as_deref()),
        cli::OrbitCommand::Ls { cluster } => controller.ls(cluster.as_deref()),
        cli::OrbitCommand::Dashboard { cluster } => {
            orbit::dashboard::run(&controller, cluster.as_deref())
        }
        cli::OrbitCommand::Attach { cluster, group } => {
            controller.attach(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Stop { cluster, group } => {
            controller.stop(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Sleep {
            cluster,
            level,
            timeout,
            group,
        } => controller.sleep(cluster.as_deref(), group.as_deref(), level, timeout),
        cli::OrbitCommand::Wake { cluster, group } => {
            controller.wake(cluster.as_deref(), group.as_deref())
        }
        cli::OrbitCommand::Rm { group } => controller.remove(&group),
        cli::OrbitCommand::Forget { node } => controller.forget(&node),
        cli::OrbitCommand::Push(push) => controller.push(
            &push.core,
            &push.to,
            push.rank,
            &mut push.run_args(),
            push.transfer_streams,
        ),
        cli::OrbitCommand::Cores { cluster } => controller.cores(cluster.as_deref()),
        cli::OrbitCommand::Discover { timeout } => orbit::controller::Controller::discover(timeout),
        cli::OrbitCommand::Check {
            cluster,
            roce_ring,
            roce_chain,
            roce_proxy,
            roce_switch_only,
            write,
        } => controller
            .check(
                cluster.as_deref(),
                cluster::Shape::from_flags(roce_ring, roce_chain, roce_proxy),
                roce_switch_only,
                write,
            )
            .map(|_| ()),
        cli::OrbitCommand::Prepare {
            recipe,
            cluster,
            gpu,
            rendezvous_port,
            export_options,
        } => controller.prepare(
            &recipe,
            cluster.as_deref(),
            gpu,
            rendezvous_port,
            &export_options,
        ),
        cli::OrbitCommand::Apply { dry_run } => {
            let defaults = cli::Run::orbit_defaults();
            controller.apply(dry_run, &defaults).map(|_| ())
        }
        cli::OrbitCommand::Update {
            cluster,
            nodes,
            version,
            stop,
            force,
            dry_run,
        } => {
            let defaults = cli::Run::orbit_defaults();
            controller.update(
                orbit::controller::UpdateOptions {
                    cluster,
                    nodes: nodes.unwrap_or_default(),
                    version,
                    stop,
                    force,
                    dry_run,
                    config_memory_limit,
                },
                &defaults,
            )
        }
        cli::OrbitCommand::Run(run) => {
            managed::validate_orbit_run(&run).map_err(orbit::Failure::from)?;
            let run_matches = matches.subcommand_matches("run").unwrap();
            controller.run(
                run.core.as_deref(),
                run.cluster.as_deref(),
                orbit::controller::RunOptions {
                    name: run.name.clone(),
                    persistent: run.persistent,
                    nodes: run.nodes.clone(),
                    dry_run: run.dry_run,
                    gpus: if run_matches.value_source("gpus")
                        != Some(clap::parser::ValueSource::CommandLine)
                    {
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
                    roce_proxy: run.roce_proxy,
                    executable: run.executable.clone(),
                    detach: run.detach,
                    verify_weights: run.serving.verify_weights,
                    run_args: run.run_args(),
                    spec_digest_override: None,
                },
            )
        }
    }
}

/// Run a peer rank of a multi-host core: join rank zero and replay its coordinated steps until
/// rank zero drains every rank.
fn serve_peer(
    owner: NativeModel,
    cluster: &flare_helios::runtime_core::ClusterRank,
    stream: flare_helios::execution::RankStream,
    address: &str,
    mut progress: StartupProgress,
    routing: cluster::Routing,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut manifest = owner.manifests()?.remove(0);
    let mut joined = cluster::peer(&owner, cluster, stream, &progress, routing)?;
    let records = joined.records.take();
    manifest.collectives = Some(cluster::collectives(&joined.transport));
    progress.complete();
    progress.finish_animation();
    eprintln!(
        "Serving rank {} of {} for rank zero at {address}",
        cluster.rank, cluster.world
    );
    let sleep_controller = owner.sleep_controller();
    // SAFETY: The core owner and the transport stay live until rank zero confirms drain, and
    // are intentionally retained when it does not.
    let shutdown = unsafe {
        flare_helios::execution::serve_rank_with_sleep(
            manifest,
            joined.streams,
            cluster.rank,
            cluster.world,
            Some(sleep_controller),
        )
    };
    if !shutdown.drained {
        std::mem::forget(records);
        std::mem::forget(joined.transport);
        std::mem::forget(owner);
        return Err(match shutdown.error {
            Some(error) => format!("native replay did not drain: {error}"),
            None => "native replay did not drain".into(),
        }
        .into());
    }
    // Rank zero closes its store after every rank drained; the service's transfers use this
    // rank's context and registered staging, which the core owner releases.
    if let Some(records) = records
        && let Err(error) = records.join()
    {
        // The service could not confirm its drain, so its transfers may still
        // use this rank's context and registered staging.
        std::mem::forget(joined.transport);
        std::mem::forget(owner);
        return Err(format!("host prefix record service did not drain: {error}").into());
    }
    // The proxy stops before the core releases the region it posts from.
    drop(joined.transport);
    drop(owner);
    match shutdown.error {
        Some(error) => Err(error.into()),
        None => Ok(()),
    }
}

fn serve(
    owner: NativeModel,
    config: serde_json::Value,
    mut progress: StartupProgress,
    cluster: Option<(
        flare_helios::runtime_core::ClusterRank,
        Vec<flare_helios::execution::RankStream>,
    )>,
    routing: cluster::Routing,
    advertise: bool,
    cost_cache: bool,
    qos_verifier: Option<flare_helios::server::QosVerifierConfig>,
) -> Result<(), Box<dyn std::error::Error>> {
    if cluster.is_none() {
        return serve_local(owner, config, progress, advertise, cost_cache, qos_verifier);
    }
    // SAFETY: This executable loads a trusted core and retains its resources
    // until the native server confirms every replay stream has drained.
    let phase = progress.phase("Load tokenizer", None);
    let mut manifests = owner.manifests()?;
    let mut manifest = manifests.remove(0);
    let mut transport = None;
    let peers = match cluster {
        Some((_, streams)) => {
            let joined = cluster::rank_zero(&owner, streams, &progress, routing)?;
            manifest.collectives = Some(cluster::collectives(&joined.transport));
            transport = Some(joined.transport);
            Some(flare_helios::execution::RankPeers::Processes(
                joined.streams,
            ))
        }
        None => (!manifests.is_empty())
            .then_some(flare_helios::execution::RankPeers::Threads(manifests)),
    };
    let mut bootstrap = Bootstrap::load(&config.to_string(), &manifest)?;
    managed::apply_server_config(&mut bootstrap.server, qos_verifier)?;
    let vocab = if bootstrap.model.contract.vocabulary > 0 {
        bootstrap.model.contract.vocabulary
    } else {
        bootstrap.model.contract.input_vocabulary
    };
    phase.finish(format!("{vocab} token vocabulary"));
    let phase = progress.phase("Start server", None);
    let context_tokens = bootstrap.model.limits.max_sequence_tokens;
    let server = match unsafe {
        Server::start(
            manifest,
            bootstrap.model,
            bootstrap.frontend,
            bootstrap.images,
            bootstrap.server,
            peers,
        )
    } {
        Ok(server) => {
            server.attach_async_transfers(owner.async_transfer_handles());
            server.attach_sleep_controller(owner.sleep_controller());
            server
        }
        Err(error) => {
            if !error.drained {
                std::mem::forget(transport);
                std::mem::forget(owner);
            }
            return Err(error.message.into());
        }
    };
    phase.finish(format!(
        "http://{} · {context_tokens} tokens/request",
        server.address()
    ));
    progress.complete();
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
    }
    progress.finish_animation();
    let advertisement = advertised(&server, advertise);
    if let Err(error) = server.start_dashboard() {
        eprintln!("Could not start dashboard: {error}");
    }
    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}
    // Clients stop discovering the endpoint before its listener closes.
    drop(advertisement);
    server.stop_dashboard();
    // Allow the terminal multiplexer to finish restoring the main screen.
    std::thread::sleep(Duration::from_millis(50));
    let phase = progress.phase("Shut down server", None);
    let shutdown = server.close();
    if !shutdown.drained {
        std::mem::forget(transport);
        std::mem::forget(owner);
        return Err(match shutdown.error {
            Some(error) => format!("native replay did not drain: {error}"),
            None => "native replay did not drain".into(),
        }
        .into());
    }
    if let Some(error) = shutdown.error {
        return Err(error.into());
    }
    if !STOP.load(Ordering::Relaxed) {
        return Err("native server stopped unexpectedly".into());
    }
    drop(server);
    // The proxy stops before the core releases the region it posts from.
    drop(transport);
    drop(owner);
    phase.finish("");
    Ok(())
}

/// Advertises a started server's HTTP endpoint over mDNS unless `enabled` is false or its
/// listener is bound to a loopback address. A failure is reported and leaves serving unchanged.
fn advertised(server: &Server, enabled: bool) -> Option<flare::mdns::Advertisement> {
    if !enabled {
        return None;
    }
    flare::mdns::Advertisement::start(server).unwrap_or_else(|error| {
        eprintln!("Could not advertise over mDNS: {error}");
        None
    })
}

/// Terminal lifecycle around the same owning server session used by native applications.
fn serve_local(
    owner: NativeModel,
    config: serde_json::Value,
    mut progress: StartupProgress,
    advertise: bool,
    cost_cache: bool,
    qos_verifier: Option<flare_helios::server::QosVerifierConfig>,
) -> Result<(), Box<dyn std::error::Error>> {
    let phase = progress.phase("Load tokenizer", None);
    let mut loaded = flare_helios::server::LoadedSession::new(owner, config)?;
    #[cfg(target_os = "linux")]
    if cost_cache && let Ok(home) = environment::home_directory() {
        loaded.set_graph_cost_cache_root(home.join(".cache/flare/scheduler-costs"));
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cost_cache;
    loaded.server_config_mut().log_to_stderr = true;
    managed::apply_server_config(loaded.server_config_mut(), qos_verifier)?;
    phase.finish("tokenizer ready");
    let phase = progress.phase("Start server", None);
    let session = loaded.start().map_err(|failure| failure.message)?;
    let server = session.server();
    phase.finish(format!("http://{}", server.address()));
    progress.complete();
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGINT, stop as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, stop as *const () as libc::sighandler_t);
    }
    #[cfg(windows)]
    unsafe {
        // Loading keeps the default Ctrl-C termination; nothing reads STOP before serving.
        if windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(stop_console), 1) == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    progress.finish_animation();
    let advertisement = advertised(server, advertise);
    if let Err(error) = server.start_dashboard() {
        eprintln!("Could not start dashboard: {error}");
    }
    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}
    // Clients stop discovering the endpoint before its listener closes.
    drop(advertisement);
    server.stop_dashboard();
    std::thread::sleep(Duration::from_millis(50));
    let phase = progress.phase("Shut down server", None);
    let shutdown = session.close();
    if !shutdown.drained {
        return Err(shutdown
            .error
            .unwrap_or_else(|| "native replay did not drain".into())
            .into());
    }
    if let Some(error) = shutdown.error {
        return Err(error.into());
    }
    if !STOP.load(Ordering::Relaxed) {
        return Err("native server stopped unexpectedly".into());
    }
    drop(session);
    phase.finish("");
    Ok(())
}

#[cfg(windows)]
unsafe extern "system" fn stop_console(event: u32) -> i32 {
    use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, CTRL_C_EVENT};
    if matches!(event, CTRL_C_EVENT | CTRL_BREAK_EVENT) {
        STOP.store(true, Ordering::Relaxed);
        1
    } else {
        0
    }
}

fn extract_code_config_override(
    args: &mut Vec<std::ffi::OsString>,
) -> Result<Option<std::path::PathBuf>, String> {
    let mut found: Option<std::path::PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            break;
        }
        if arg == "--config" {
            if i + 1 >= args.len() {
                return Err("`--config` requires a path argument".into());
            }
            let path = std::path::PathBuf::from(args.remove(i + 1));
            args.remove(i);
            if found.is_some() {
                return Err("`--config` may only be specified once".into());
            }
            found = Some(path);
            continue;
        }
        if let Some(value) = args[i]
            .to_str()
            .and_then(|raw| raw.strip_prefix("--config="))
            .map(std::path::PathBuf::from)
        {
            if value.as_os_str().is_empty() {
                return Err("`--config` requires a non-empty path argument".into());
            }
            args.remove(i);
            if found.is_some() {
                return Err("`--config` may only be specified once".into());
            }
            found = Some(value);
            continue;
        }
        i += 1;
    }
    Ok(found)
}

#[cfg(any(target_os = "linux", test))]
fn resolve_code_server_defaults(
    configuration: &config::Configuration,
    home: &std::path::Path,
) -> Result<(Option<String>, Option<String>), Box<dyn std::error::Error>> {
    // `[server]` configures `flare run`'s listen address, not a remote `flare code` target.
    // Leaving `server_url` unset lets `flare code` discover servers via mDNS unless `--url` is
    // passed explicitly.
    let raw_key = configuration
        .api_key_with_home(None, Some(home))
        .map_err(|error| error.to_string())?;
    let api_key = (!raw_key.trim().is_empty()).then_some(raw_key);
    Ok((None, api_key))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use clap::Parser as _;
    use flare_helios::core::cache::{CoreSource, Root, model_key};
    use flare_helios::core::reader;

    fn run_args(
        core: &Path,
        profile: &Path,
        model_root: &Path,
        trust_store: &Path,
        approved: Option<&flare_helios::runtime_core::Publisher>,
    ) -> crate::cli::Run {
        let mut arguments = vec![
            "flare".to_owned(),
            "run".to_owned(),
            core.to_str().unwrap().to_owned(),
            "--publisher-keys".to_owned(),
            profile.to_str().unwrap().to_owned(),
            "--core-cache".to_owned(),
            model_root.to_str().unwrap().to_owned(),
            "--trust-store".to_owned(),
            trust_store.to_str().unwrap().to_owned(),
            "--offline".to_owned(),
        ];
        if let Some(publisher) = approved {
            arguments.extend([
                "--dangerously-approve-key".to_owned(),
                publisher.fingerprint(),
                "--dangerously-accept-publisher".to_owned(),
                publisher.namespace.clone(),
            ]);
        }
        let cli = crate::cli::Cli::try_parse_from(arguments).unwrap();
        match cli.command {
            crate::cli::Command::Run(run) => *run,
            _ => panic!("expected run command"),
        }
    }

    pub(super) fn install_fixture(
        core: &Path,
        publisher: &flare_helios::runtime_core::Publisher,
        model_root: &Path,
        entry: &str,
    ) -> (Root, String) {
        let store = Root::open(model_root).unwrap();
        let metadata = reader::Metadata::open(core).unwrap();
        let selections = crate::cache_support::select_deployments(
            &metadata,
            std::slice::from_ref(publisher),
            &[1],
        )
        .unwrap();
        let source = CoreSource::open(core, std::slice::from_ref(publisher), selections[0])
            .unwrap()
            .union(std::slice::from_ref(publisher), &selections)
            .unwrap();
        let installed = store
            .install_core(source, &model_key("owner/offline").unwrap(), entry)
            .unwrap();
        let entry_id = installed.id().to_owned();
        drop(installed);
        (store, entry_id)
    }

    #[test]
    fn actual_load_core_resolves_local_defaults_and_pinned_versions_before_hub() {
        let temp = tempfile::tempdir().unwrap();
        let (core, profile, publisher, _) = crate::hub::tests::signed_payload_fixture(temp.path());
        let model_root = temp.path().join("models");
        let (store, first) = install_fixture(&core, &publisher, &model_root, "first");
        let (_, second) = install_fixture(&core, &publisher, &model_root, "second");
        let model = model_key("owner/offline").unwrap();
        store
            .publish_entry(&store.entry(&model, &second).unwrap())
            .unwrap();
        for (input, expected) in [
            ("owner/offline".to_owned(), second.clone()),
            (format!("owner/offline@{first}"), first),
        ] {
            let mut args = run_args(
                Path::new(&input),
                &profile,
                &model_root,
                &temp.path().join("trust.toml"),
                Some(&publisher),
            );
            args.serving.hub.offline = false;
            args.serving.hub.token_file = Some(temp.path().join("missing-token"));
            let mut progress = flare_helios::startup::StartupProgress::silent();
            let (path, _, _, lease) = super::load_core(&args, &mut progress).unwrap();
            assert_eq!(lease.as_ref().unwrap().id(), expected);
            assert_eq!(
                path,
                lease.as_ref().unwrap().directory().canonicalize().unwrap()
            );
            assert!(store.evict(&model, &expected).is_err());
            assert_eq!(store.resolve(&model).unwrap().unwrap().id(), second);
        }
        let args = run_args(
            Path::new("owner/offline@absent"),
            &profile,
            &model_root,
            &temp.path().join("trust.toml"),
            Some(&publisher),
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        assert!(
            super::load_core(&args, &mut progress)
                .err()
                .unwrap()
                .to_string()
                .contains("absent")
        );
        store.clear_default(&model).unwrap();
        let args = run_args(
            Path::new("owner/offline"),
            &profile,
            &model_root,
            &temp.path().join("trust.toml"),
            Some(&publisher),
        );
        assert!(
            super::load_core(&args, &mut progress)
                .err()
                .unwrap()
                .to_string()
                .contains("no selected default")
        );
    }

    #[test]
    fn actual_load_core_leases_managed_local_entries_and_releases_on_failure() {
        let temp = tempfile::tempdir().unwrap();
        let (core, profile, publisher, _commit) =
            crate::hub::tests::signed_payload_fixture(temp.path());
        let model_root = temp.path().join("flare");
        let trust_store = temp.path().join("trust.toml");
        let key = model_key("owner/offline").unwrap();

        let (store, entry_id) = install_fixture(&core, &publisher, &model_root, "loaded-entry");
        let cached_primary = {
            let entry = store.entry(&key, &entry_id).unwrap();
            let path = entry.directory().join("model.safetensors");
            drop(entry);
            path
        };
        let run = run_args(
            &cached_primary,
            &profile,
            &model_root,
            &trust_store,
            Some(&publisher),
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        let (_, authorized, signing, lease) = super::load_core(&run, &mut progress).unwrap();
        assert!(lease.is_some(), "load_core returned no managed-entry lease");
        assert!(store.evict(&key, &entry_id).is_err());
        drop(lease);
        drop(authorized);
        drop(signing);
        store.evict(&key, &entry_id).unwrap();

        let (store, entry_id) = install_fixture(&core, &publisher, &model_root, "failed-entry");
        let cached_primary = {
            let entry = store.entry(&key, &entry_id).unwrap();
            let path = entry.directory().join("model.safetensors");
            drop(entry);
            path
        };
        let empty_profile = temp.path().join("empty-publisher.json");
        std::fs::write(&empty_profile, b"[]").unwrap();
        let failed_trust_store = temp.path().join("failed-trust.toml");
        let run = run_args(
            &cached_primary,
            &empty_profile,
            &model_root,
            &failed_trust_store,
            None,
        );
        let mut progress = flare_helios::startup::StartupProgress::silent();
        assert!(
            super::load_core(&run, &mut progress).is_err(),
            "load_core should fail without an accepted signer"
        );
        // The failed load dropped its entry lease, so eviction is possible.
        store.evict(&key, &entry_id).unwrap();
    }

    #[test]
    fn resolve_core_gpus_propagates_placement_errors_instead_of_falling_back_to_zero_range() {
        use flare_helios::runtime_core::{
            DeviceMemoryClass,
            policy::{DeploymentCandidate, GpuTopology, VisibleGpu},
        };

        let gib = 1u64 << 30;
        let display_only = GpuTopology {
            gpus: vec![VisibleGpu {
                ordinal: 0,
                architecture: [8, 6],
                platform: None,
                memory_class: DeviceMemoryClass::Discrete,
                total_bytes: 12 * gib,
                free_bytes: 11 * gib,
            }],
            nvlink_pairs: vec![],
        };
        let mixed_one_compute = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [8, 6],
                    platform: None,
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 12 * gib,
                    free_bytes: 11 * gib,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 32 * gib,
                    free_bytes: 30 * gib,
                },
            ],
            nvlink_pairs: vec![],
        };
        let tp2_candidate = DeploymentCandidate {
            id: "sm120-tp2".into(),
            tensor_parallel: 2,
            architecture: [12, 0],
            resident: true,
            min_per_gpu_bytes: 20 * gib,
        };
        let huge_tp1_candidate = DeploymentCandidate {
            id: "sm120-tp1".into(),
            tensor_parallel: 1,
            architecture: [12, 0],
            resident: true,
            min_per_gpu_bytes: 48 * gib,
        };

        // NoCompatibleGpu must surface directly rather than selecting ordinal 0.
        let no_compat = super::resolve_core_gpus(
            Some(&display_only),
            Some(tp2_candidate.clone()),
            None,
            2,
        )
        .unwrap_err()
        .to_string();
        assert!(no_compat.contains("no visible GPU matches"), "{no_compat}");

        // InsufficientCompatibleGpus must surface directly rather than selecting [0, 1].
        let insuff = super::resolve_core_gpus(
            Some(&mixed_one_compute),
            Some(tp2_candidate),
            None,
            2,
        )
        .unwrap_err()
        .to_string();
        assert!(insuff.contains("requires at least 2 compatible GPU"), "{insuff}");

        // Infeasible with reported total_bytes > 0 must fail directly.
        let infeasible = super::resolve_core_gpus(
            Some(&mixed_one_compute),
            Some(huge_tp1_candidate),
            None,
            1,
        )
        .unwrap_err()
        .to_string();
        assert!(infeasible.contains("exceeding device capacity/limit"), "{infeasible}");

        // Without probed topology, fall back to 0..local_ranks.
        assert_eq!(super::resolve_core_gpus(None, None, None, 2).unwrap().gpus, vec![0, 1]);
    }

    #[test]
    fn placement_allows_automatic_concurrency_step_down_on_tight_gpu_and_enforces_explicit() {
        use flare_helios::runtime_core::{
            DeploymentCapabilities, DeviceMemoryClass, EngramMemoryProfile, EngramRankBytes,
            KvPlaneBounds, LoadOptions, MemoryLimit, MemorySnapshot, RankMemoryProfile,
            policy::{DeploymentCandidate, GpuTopology, VisibleGpu},
        };

        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        // 54 GiB fixed weights, 16-slot max_active, 64-token pages @ 4 MiB/page:
        // - 16-slot progressive KV floor = 2,048 pages = 8 GiB -> 62+ GiB > 60 GiB free
        // - 1-slot KV floor = 128 pages = 512 MiB -> ~55 GiB <= 60 GiB free
        let caps = DeploymentCapabilities {
            index: 0,
            deployment_id: "spark-tp1".into(),
            hardware_identity: "gb10".into(),
            architecture: [12, 1],
            rank_architectures: Vec::new(),
            tensor_parallel: 1,
            cluster_world: None,
            cluster_topology: 0,
            peer_group_size: 0,
            engram_owner_ranks: Vec::new(),
            has_device_pool: false,
            has_async_transfers: false,
            has_external_extents: false,
            has_mapped_host_weights: false,
            max_active: 16,
            speculative_widths: Vec::new(),
            max_draft_tokens: 0,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            spec_draft_page_offset: 0,
            plain_draft_page_offset: 0,
            max_sequence_tokens: 131_072,
            page_tokens: 64,
            logical_page_tokens: 64,
            reserve_bytes: 0,
            transient_video_headroom_bytes: 0,
            engram: EngramMemoryProfile::default(),
            input_window_bytes: 0,
            source_window_bytes: 0,
            has_codec_layout: false,
            has_gpu_codec_module: false,
            ranks: vec![RankMemoryProfile {
                rank: 0,
                fixed_device_bytes: 54 * gib,
                fixed_mapped_host_bytes: 0,
                uses_tma: false,
                device_pools: Vec::new(),
                kv_planes: vec![KvPlaneBounds {
                    name: "kv".into(),
                    unit_bytes: 4 * mib,
                    alignment: 2 * mib,
                    maximum: 65_536,
                    pin_in_device: false,
                    replicated: false,
                }],
                state_row_name: String::new(),
                state_row_unit_bytes: 0,
                state_row_alignment: 0,
                state_row_maximum: 0,
                codec_fields: Vec::new(),
                async_channels: Vec::new(),
                has_external_extents: false,
                engram: EngramRankBytes::default(),
            }],
        };
        let host = MemorySnapshot {
            free: 60 * gib,
            total: 64 * gib,
        };
        let topo = GpuTopology {
            gpus: vec![VisibleGpu {
                ordinal: 0,
                architecture: [12, 1],
                platform: Some("gb10"),
                memory_class: DeviceMemoryClass::UnifiedDedicated,
                total_bytes: 64 * gib,
                free_bytes: 60 * gib,
            }],
            nvlink_pairs: Vec::new(),
        };

        // Omitting `--max-concurrency` evaluates single-request minimum so loader step-down runs.
        let auto_opts = LoadOptions::default();
        let auto_min = super::placement_min_per_gpu_bytes(
            &caps,
            &auto_opts,
            DeviceMemoryClass::UnifiedDedicated,
            host,
            54 * gib,
        )
        .unwrap();
        assert!(auto_min < 60 * gib, "auto_min={auto_min}");
        let auto_cand = DeploymentCandidate {
            id: caps.deployment_id.clone(),
            tensor_parallel: 1,
            architecture: [12, 1],
            resident: true,
            min_per_gpu_bytes: auto_min,
        };
        assert_eq!(
            super::resolve_core_gpus(Some(&topo), Some(auto_cand.clone()), None, 1).unwrap().gpus,
            vec![0]
        );
        // The same single-request floor exceeds the shared unified 50% ceiling.
        let mut shared = topo.clone();
        shared.gpus[0].memory_class = DeviceMemoryClass::UnifiedShared;
        let select =
            |limit| super::resolve_core_gpus(Some(&shared), Some(auto_cand.clone()), limit, 1);
        let err = select(None).unwrap_err().to_string();
        assert!(err.contains("--memory-limit greedy"), "{err}");
        assert_eq!(select(Some(MemoryLimit::Greedy)).unwrap().gpus, vec![0]);

        // Explicit `--max-concurrency 16` requires the full 16-slot floor and fails closed.
        let explicit_opts = LoadOptions {
            max_concurrency: Some(16),
            ..LoadOptions::default()
        };
        let explicit_min = super::placement_min_per_gpu_bytes(
            &caps,
            &explicit_opts,
            DeviceMemoryClass::UnifiedDedicated,
            host,
            54 * gib,
        )
        .unwrap();
        assert!(explicit_min > 60 * gib, "explicit_min={explicit_min}");
        let explicit_cand = DeploymentCandidate {
            min_per_gpu_bytes: explicit_min,
            ..auto_cand.clone()
        };
        let err = super::resolve_core_gpus(Some(&topo), Some(explicit_cand), None, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("busy"), "{err}");

        // A genuinely occupied GPU below even the single-request footprint still fails closed.
        let busy_topo = GpuTopology {
            gpus: vec![VisibleGpu {
                free_bytes: 40 * gib,
                ..topo.gpus[0].clone()
            }],
            nvlink_pairs: Vec::new(),
        };
        let busy_err = super::resolve_core_gpus(Some(&busy_topo), Some(auto_cand), None, 1)
            .unwrap_err()
            .to_string();
        assert!(busy_err.contains("busy"), "{busy_err}");

        // Invalid KV-limit options propagate directly instead of falling back to fixed weights.
        let mut mtp_caps = caps.clone();
        mtp_caps.speculative_widths = vec![2];
        mtp_caps.max_draft_tokens = 1;
        mtp_caps.spec_draft_page_offset = 2;
        let bad_tokens_opts = LoadOptions {
            kv_cache_limit: flare_helios::runtime_core::KvCacheLimit::Tokens(
                std::num::NonZeroU64::new(128).unwrap(),
            ),
            ..LoadOptions::default()
        };
        let kv_err = super::placement_min_per_gpu_bytes(
            &mtp_caps,
            &bad_tokens_opts,
            DeviceMemoryClass::UnifiedDedicated,
            host,
            54 * gib,
        )
        .unwrap_err()
        .to_string();
        assert!(kv_err.contains("KV cache limit"), "{kv_err}");

        let mut short_ctx_caps = caps;
        short_ctx_caps.max_sequence_tokens = 256; // 4 pages < 8 explicit slots
        let bad_ctx_opts = LoadOptions {
            kv_cache_limit: flare_helios::runtime_core::KvCacheLimit::Context,
            max_concurrency: Some(8),
            ..LoadOptions::default()
        };
        let ctx_err = super::placement_min_per_gpu_bytes(
            &short_ctx_caps,
            &bad_ctx_opts,
            DeviceMemoryClass::UnifiedDedicated,
            host,
            54 * gib,
        )
        .unwrap_err()
        .to_string();
        assert!(ctx_err.contains("KV cache limit"), "{ctx_err}");
    }

    #[test]
    fn resolve_core_gpus_unknown_memory_fallback_filters_small_gpus_and_keeps_nvlink() {
        use flare_helios::runtime_core::{
            DeviceMemoryClass,
            policy::{DeploymentCandidate, GpuTopology, VisibleGpu},
        };

        let gib = 1u64 << 30;
        let cand = DeploymentCandidate {
            id: "tp2".into(),
            tensor_parallel: 2,
            architecture: [12, 0],
            resident: true,
            min_per_gpu_bytes: 24 * gib,
        };
        // GPU 0 has known-insufficient 8 GiB VRAM; GPUs 2 and 3 form an NVLink pair (GPU 3
        // missing memory info); GPU 1 has unknown memory without NVLink.
        let topo = GpuTopology {
            gpus: vec![
                VisibleGpu {
                    ordinal: 0,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 8 * gib,
                    free_bytes: 8 * gib,
                },
                VisibleGpu {
                    ordinal: 1,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 0,
                    free_bytes: 0,
                },
                VisibleGpu {
                    ordinal: 2,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 48 * gib,
                    free_bytes: 46 * gib,
                },
                VisibleGpu {
                    ordinal: 3,
                    architecture: [12, 0],
                    platform: Some("gb202"),
                    memory_class: DeviceMemoryClass::Discrete,
                    total_bytes: 0,
                    free_bytes: 0,
                },
            ],
            nvlink_pairs: vec![(2, 3)],
        };
        let placement = super::resolve_core_gpus(Some(&topo), Some(cand.clone()), None, 2).unwrap();
        assert_eq!(placement.gpus, vec![2, 3]);
        assert_eq!(placement.used_nvlink_clique, Some(true));

        // If only one GPU is eligible after excluding known-undersized GPUs, stay Infeasible.
        let too_few = GpuTopology {
            gpus: vec![topo.gpus[0].clone(), topo.gpus[1].clone()],
            nvlink_pairs: Vec::new(),
        };
        assert!(super::resolve_core_gpus(Some(&too_few), Some(cand), None, 2).is_err());
    }

    #[test]
    fn code_config_defaults_use_shared_configuration_loader_and_fail_fast() {
        let home = tempfile::tempdir().unwrap();
        let key_path = home.path().join("api.key");
        std::fs::write(&key_path, "secret-from-file\n").unwrap();

        let cfg = crate::config::Configuration::parse(&format!(
            "[server]\nhost = \"0.0.0.0\"\nport = 8123\napi_key_file = {}\n",
            toml::Value::String(key_path.display().to_string())
        ))
        .unwrap();
        let (url, key) = super::resolve_code_server_defaults(&cfg, home.path()).unwrap();
        assert_eq!(url, None);
        assert_eq!(key.as_deref(), Some("secret-from-file"));

        // Unreadable api_key_file must fail fast instead of silently returning None.
        let bad_cfg = crate::config::Configuration::parse(
            "[server]\nport = 8123\napi_key_file = \"/nonexistent/flare-code-missing.key\"\n",
        )
        .unwrap();
        assert!(super::resolve_code_server_defaults(&bad_cfg, home.path()).is_err());

        // Trailing `--config` after `code` is extracted cleanly without touching args after `--`.
        let mut args = vec![
            std::ffi::OsString::from("exec"),
            std::ffi::OsString::from("--config"),
            std::ffi::OsString::from("/tmp/custom.toml"),
            std::ffi::OsString::from("--"),
            std::ffi::OsString::from("--config"),
            std::ffi::OsString::from("literal"),
        ];
        assert_eq!(
            super::extract_code_config_override(&mut args).unwrap(),
            Some(std::path::PathBuf::from("/tmp/custom.toml"))
        );
        assert_eq!(
            args,
            vec![
                std::ffi::OsString::from("exec"),
                std::ffi::OsString::from("--"),
                std::ffi::OsString::from("--config"),
                std::ffi::OsString::from("literal"),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn hosts_cannot_be_combined_with_rendezvous_token_file() {
        use clap::Parser;

        let make = |argv: &[&str]| match crate::cli::Cli::try_parse_from(argv).unwrap().command {
            crate::cli::Command::Run(run) => *run,
            other => panic!("expected Run, got {other:?}"),
        };
        let both = make(&[
            "flare",
            "run",
            "m.safetensors",
            "--hosts",
            "peer1",
            "--rendezvous-token-file",
            "/tmp/rv.key",
        ]);
        let err = super::validate_hosts_and_token_file(&both).unwrap_err();
        assert!(err.contains("--rendezvous-token-file"), "{err}");
        assert!(
            super::validate_hosts_and_token_file(&make(&["flare", "run", "m.safetensors", "--hosts", "peer1"]))
                .is_ok()
        );
        let token_only = make(&[
            "flare",
            "run",
            "m.safetensors",
            "--rendezvous-token-file",
            "/tmp/rv.key",
        ]);
        assert!(super::validate_hosts_and_token_file(&token_only).is_ok());
        let single_err = super::validate_single_host_flags(&token_only).unwrap_err();
        assert!(single_err.contains("multi-host core"), "{single_err}");
        assert!(super::validate_single_host_flags(&make(&["flare", "run", "m.safetensors"])).is_ok());
    }

    #[test]
    fn orbit_offline_disables_background_update() {
        let parse = |argv: &[&str]| crate::cli::Cli::try_parse_from(argv).unwrap().command;
        let run_offline = parse(&["flare", "orbit", "run", "org/model", "--offline"]);
        assert!(!super::command_update_policy(&run_offline).background_update);
        let run_online = parse(&["flare", "orbit", "run", "org/model"]);
        assert!(super::command_update_policy(&run_online).background_update);

        let push_offline = parse(&[
            "flare", "orbit", "push", "org/model", "--to", "node1", "--offline",
        ]);
        assert!(!super::command_update_policy(&push_offline).background_update);
        let push_online = parse(&["flare", "orbit", "push", "org/model", "--to", "node1"]);
        assert!(super::command_update_policy(&push_online).background_update);
    }
}

#[cfg(unix)]
fn validate_hosts_and_token_file(args: &cli::Run) -> Result<(), String> {
    if !args.hosts.is_empty() && args.rendezvous_token_file.is_some() {
        return Err(
            "--rendezvous-token-file cannot be combined with --hosts; Orbit provisions an ephemeral token automatically"
                .into(),
        );
    }
    Ok(())
}

#[cfg(unix)]
fn validate_single_host_flags(args: &cli::Run) -> Result<(), String> {
    if args.rendezvous_token_file.is_some() {
        return Err("--rendezvous-token-file requires a multi-host core".into());
    }
    Ok(())
}
