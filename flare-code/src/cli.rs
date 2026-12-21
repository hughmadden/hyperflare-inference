/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Command-line entrypoint for interactive `flare code` TUI and headless `flare code exec`.

use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};
use tokio::sync::watch;

use crate::{
    AgentSession, AnswerFormat, AutoAllowApproval, AutoDenyApproval, HarnessConfig,
    client::{
        AI_GATEWAY_SERVICE_TYPE, DEFAULT_LOOPBACK_URL, DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        StartupServerSelection, discover_servers, select_startup_server,
    },
    theme::TuiPreferences,
    tui,
};

#[derive(Debug, Parser)]
#[command(
    name = "flare code",
    version,
    about = "Native Rust coding agent for Flare ContinuationService servers"
)]
struct Cli {
    /// Explicit Flare server URL (skips loopback probe and mDNS discovery).
    #[arg(long, global = true)]
    url: Option<String>,

    /// Bearer API key for authenticated Flare servers.
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Allow flagged shell commands and out-of-repo file operations without prompting.
    #[arg(long, global = true)]
    allow_unsafe: bool,

    /// Skip the repository's `AGENTS.md` guidance when composing the system prompt.
    #[arg(long, global = true)]
    no_agents_md: bool,

    /// Repository root directory (defaults to the current working directory).
    #[arg(long, global = true)]
    repo: Option<PathBuf>,

    /// Resume a saved session ID for this repository.
    #[arg(long)]
    resume: Option<String>,

    /// Optional initial prompt submitted immediately on interactive launch.
    prompt: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single non-interactive agent turn and exit.
    Exec(ExecArgs),
}

#[derive(Debug, Args)]
struct ExecArgs {
    /// Emit structured newline-delimited JSON `AgentEvent` records to stdout.
    #[arg(long)]
    json: bool,

    /// Path to a JSON Schema file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_lark")]
    output_schema: Option<PathBuf>,

    /// Path to a Lark grammar file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_schema")]
    output_lark: Option<PathBuf>,

    /// Resume a saved session ID before running this prompt.
    #[arg(long)]
    resume: Option<String>,

    /// Task prompt to execute.
    prompt: String,
}

/// Server connection and host defaults resolved once by `flare-cli` from `Configuration::load`
/// (`~/.config/flare/config.toml` or `--config`) and `flare::environment::home_directory()`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliServerDefaults {
    pub server_url: Option<String>,
    pub api_key: Option<String>,
    pub home_dir: Option<PathBuf>,
}

fn build_harness_config(
    cli: &Cli,
    defaults: &CliServerDefaults,
    resume_override: Option<String>,
) -> Result<HarnessConfig, String> {
    let repo_root = match &cli.repo {
        Some(path) => path.clone(),
        None => std::env::current_dir().map_err(|err| format!("failed to read cwd: {err}"))?,
    };

    let mut config = HarnessConfig::new(repo_root);
    config.server_url = cli.url.clone().or_else(|| defaults.server_url.clone());
    config.api_key = cli.api_key.clone().or_else(|| defaults.api_key.clone());
    config.home_dir = defaults.home_dir.clone();
    config.resume_session_id = resume_override.or_else(|| cli.resume.clone());
    config.allow_unsafe = cli.allow_unsafe;
    config.load_agents_md = !cli.no_agents_md;
    Ok(config)
}

async fn run_exec(cli: &Cli, defaults: &CliServerDefaults, args: &ExecArgs) -> ExitCode {
    let answer_format = if let Some(schema_path) = &args.output_schema {
        match fs::read_to_string(schema_path) {
            Ok(text) => AnswerFormat::JsonSchema(text),
            Err(err) => {
                eprintln!(
                    "flare code: failed to read --output-schema {}: {err}",
                    schema_path.display()
                );
                return ExitCode::from(2);
            }
        }
    } else if let Some(lark_path) = &args.output_lark {
        match fs::read_to_string(lark_path) {
            Ok(text) => AnswerFormat::Lark(text),
            Err(err) => {
                eprintln!(
                    "flare code: failed to read --output-lark {}: {err}",
                    lark_path.display()
                );
                return ExitCode::from(2);
            }
        }
    } else {
        AnswerFormat::None
    };

    let config = match build_harness_config(cli, defaults, args.resume.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    let mut session = match AgentSession::connect(config).await {
        Ok(session) => session,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    let (cancel_tx, cancel_rx) = watch::channel(false);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = cancel_tx.send(true);
        }
    });

    let emit_json = args.json;
    let approval: &dyn crate::ApprovalHandler = if cli.allow_unsafe {
        &AutoAllowApproval
    } else {
        &AutoDenyApproval
    };

    let outcome = session
        .run_turn(
            &args.prompt,
            answer_format,
            cancel_rx,
            move |event| {
                if emit_json
                    && let Ok(line) = serde_json::to_string(&event)
                {
                    let mut stdout = io::stdout().lock();
                    let _ = writeln!(stdout, "{line}");
                    let _ = stdout.flush();
                }
            },
            approval,
        )
        .await;

    match outcome {
        Ok(result) => {
            if !emit_json && !result.text.is_empty() {
                let mut stdout = io::stdout().lock();
                let _ = writeln!(stdout, "{}", result.text);
                let _ = stdout.flush();
            }
            if result.cancelled {
                eprintln!("flare code: turn cancelled");
                ExitCode::from(130)
            } else if result.denied_unsafe_action {
                eprintln!(
                    "flare code: unsafe action denied (pass --allow-unsafe to allow automatically)"
                );
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("flare code: {err}");
            ExitCode::from(1)
        }
    }
}

async fn run_interactive(cli: &Cli, defaults: &CliServerDefaults) -> ExitCode {
    let mut config = match build_harness_config(cli, defaults, None) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };
    // Saved interactive TUI preferences fill defaults while explicit CLI flags win.
    let home_dir = defaults.home_dir.as_deref();
    let mut prefs = TuiPreferences::load_default(home_dir);
    if !cli.allow_unsafe && prefs.auto_approve_all {
        config.allow_unsafe = true;
    }
    if !cli.no_agents_md && !prefs.load_agents_md {
        config.load_agents_md = false;
    }
    config.compaction_threshold = prefs.clamped_compaction_threshold();

    let explicit_server = config
        .server_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let mut discovered_name: Option<String> = None;

    if !explicit_server {
        let discovered =
            discover_servers(config.api_key.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT).await;
        match select_startup_server(
            &discovered,
            prefs.last_server_url.as_deref(),
            prefs.last_server_name.as_deref(),
            prefs.last_server_model.as_deref(),
        ) {
            StartupServerSelection::Selected(srv) => {
                config.server_url = Some(srv.url);
                discovered_name = Some(srv.name);
            }
            StartupServerSelection::Multiple(servers) => {
                match tui::run_startup_server_picker(
                    servers,
                    prefs.palette(),
                    config.api_key.clone(),
                )
                .await
                {
                    Ok(Some(chosen)) => {
                        config.server_url = Some(chosen.url);
                        discovered_name = Some(chosen.name);
                    }
                    Ok(None) => return ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("flare code: {err}");
                        return ExitCode::from(1);
                    }
                }
            }
            StartupServerSelection::NoneFound => {
                eprintln!(
                    "flare code: {DEFAULT_LOOPBACK_URL}/health was unreachable and no {AI_GATEWAY_SERVICE_TYPE} services were found; pass --url <URL>"
                );
                return ExitCode::from(1);
            }
        }
    }

    let session = match AgentSession::connect(config).await {
        Ok(session) => session,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    // Remember the connected `(server, model)` when selected via discovery so future runs
    // reconnect straight to it as long as that server is still advertising the same model.
    if !explicit_server {
        prefs.last_server_url = Some(session.client().base_url().to_owned());
        prefs.last_server_name = discovered_name;
        prefs.last_server_model = Some(session.capabilities().model_id.clone());
        let _ = prefs.save_default(home_dir);
    }

    match tui::run_tui(session, cli.prompt.clone(), defaults.home_dir.clone()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("flare code: {err}");
            ExitCode::from(1)
        }
    }
}

/// Builds the full `argv` passed to `flare code`, prepending `"flare code"`.
pub fn build_subcommand_argv(args: &[OsString]) -> Vec<OsString> {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push(OsString::from("flare code"));
    argv.extend(args.iter().cloned());
    argv
}

/// Executes `flare code` in-process using server defaults already resolved by `flare-cli`.
pub fn run_for_flare_cli(defaults: CliServerDefaults, args: &[OsString]) -> ExitCode {
    let argv = build_subcommand_argv(args);
    run_from_args_with_defaults(argv, defaults)
}

/// Parses CLI arguments and runs the interactive TUI or `exec` subcommand on a Tokio runtime.
pub fn run_from_args<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    run_from_args_with_defaults(args, CliServerDefaults::default())
}

fn run_from_args_with_defaults<I, T>(args: I, defaults: CliServerDefaults) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = Cli::parse_from(args);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("flare code: failed to start async runtime: {err}");
            return ExitCode::from(1);
        }
    };
    runtime.block_on(async move {
        match &cli.command {
            Some(Commands::Exec(args)) => run_exec(&cli, &defaults, args).await,
            None => run_interactive(&cli, &defaults).await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn clap_accepts_tui_and_exec_subcommand_flags() {
        let tui_cli = Cli::try_parse_from([
            "flare code",
            "--url",
            "http://127.0.0.1:8000",
            "--resume",
            "s-123",
            "Inspect lib.rs",
        ])
        .expect("parse TUI args");
        assert_eq!(tui_cli.url.as_deref(), Some("http://127.0.0.1:8000"));
        assert_eq!(tui_cli.resume.as_deref(), Some("s-123"));
        assert_eq!(tui_cli.prompt.as_deref(), Some("Inspect lib.rs"));

        let exec_cli = Cli::try_parse_from([
            "flare code",
            "exec",
            "--json",
            "--output-schema",
            "schema.json",
            "--allow-unsafe",
            "Fix tests",
        ])
        .expect("parse exec args");
        assert!(exec_cli.allow_unsafe);
        match exec_cli.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.output_schema.as_deref(), Some(Path::new("schema.json")));
                assert_eq!(args.prompt, "Fix tests");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn build_subcommand_argv_prepends_name_and_preserves_trailing_args() {
        let argv = build_subcommand_argv(&[
            OsString::from("exec"),
            OsString::from("--json"),
            OsString::from("hello"),
        ]);
        let parsed = Cli::try_parse_from(&argv).expect("parse forwarded flare code argv");
        match parsed.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.prompt, "hello");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn resolved_defaults_fill_missing_cli_flags_while_explicit_flags_win() {
        let defaults = CliServerDefaults {
            server_url: Some("http://127.0.0.1:8123".into()),
            api_key: Some("cfg-secret".into()),
            home_dir: Some(PathBuf::from("/tmp/flare-home")),
        };

        let inherited_cli =
            Cli::try_parse_from(["flare code", "--repo", "/tmp/repo", "Inspect lib.rs"])
                .expect("parse inherited args");
        let inherited_cfg = build_harness_config(&inherited_cli, &defaults, None).unwrap();
        assert_eq!(
            inherited_cfg.server_url.as_deref(),
            Some("http://127.0.0.1:8123")
        );
        assert_eq!(inherited_cfg.api_key.as_deref(), Some("cfg-secret"));

        let explicit_cli = Cli::try_parse_from([
            "flare code",
            "--repo",
            "/tmp/repo",
            "--url",
            "http://127.0.0.1:9000",
            "--api-key",
            "cli-secret",
            "Inspect lib.rs",
        ])
        .expect("parse explicit args");
        let explicit_cfg = build_harness_config(&explicit_cli, &defaults, None).unwrap();
        assert_eq!(
            explicit_cfg.server_url.as_deref(),
            Some("http://127.0.0.1:9000")
        );
        assert_eq!(explicit_cfg.api_key.as_deref(), Some("cli-secret"));
    }

    #[test]
    fn no_agents_md_flag_disables_repository_guidance_loading() {
        let defaults = CliServerDefaults::default();
        let default_cli =
            Cli::try_parse_from(["flare code", "--repo", "/tmp/repo", "Inspect lib.rs"])
                .expect("parse default args");
        let default_cfg = build_harness_config(&default_cli, &defaults, None).unwrap();
        assert!(default_cfg.load_agents_md);

        let opt_out_cli = Cli::try_parse_from([
            "flare code",
            "--repo",
            "/tmp/repo",
            "--no-agents-md",
            "Inspect lib.rs",
        ])
        .expect("parse opt-out args");
        let opt_out_cfg = build_harness_config(&opt_out_cli, &defaults, None).unwrap();
        assert!(!opt_out_cfg.load_agents_md);
    }
}
