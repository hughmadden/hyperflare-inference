/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Startup validation and bounded verifier loading for signed QoS v1 rank-zero listeners.

use std::{
    fs,
    io::Read,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
};

use flare_helios::server::{QosVerifierConfig, ServerConfig};

use crate::cli;

/// Maximum bytes read from `--qos-verifier-file`: 64 KiB payload ceiling plus one sentinel byte
/// so oversized regular files fail closed in [`QosVerifierConfig::from_bytes`] without reading
/// unbounded data.
pub(crate) const MAX_VERIFIER_READ_BYTES: usize = 64 * 1024 + 1;

fn same_canonical_socket(a: SocketAddr, b: SocketAddr) -> bool {
    a.port() != 0
        && (a == b || (a.ip().to_canonical() == b.ip().to_canonical() && a.port() == b.port()))
}

fn read_bounded_verifier_bytes(path: &Path) -> Result<Vec<u8>, String> {
    let mut open = fs::OpenOptions::new();
    open.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Prevent blocking on a FIFO before inspecting file type, and reject symbolic links
        // fail-closed so the pinned verifier file cannot be redirected via symlink swapping.
        open.custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW);
    }
    let file = open.open(path).map_err(|error| {
        #[cfg(unix)]
        if error.raw_os_error() == Some(libc::ELOOP) {
            return format!(
                "QoS verifier file {} must not be a symbolic link",
                path.display()
            );
        }
        format!("cannot open QoS verifier file {}: {error}", path.display())
    })?;
    let metadata = file.metadata().map_err(|error| {
        format!("cannot inspect QoS verifier file {}: {error}", path.display())
    })?;
    if !metadata.file_type().is_file() {
        return Err(format!(
            "QoS verifier file {} must be a regular file",
            path.display()
        ));
    }
    let initial_capacity = usize::try_from(metadata.len())
        .unwrap_or(MAX_VERIFIER_READ_BYTES)
        .min(MAX_VERIFIER_READ_BYTES);
    let mut raw = Vec::with_capacity(initial_capacity);
    file.take(MAX_VERIFIER_READ_BYTES as u64)
        .read_to_end(&mut raw)
        .map_err(|error| format!("cannot read QoS verifier file {}: {error}", path.display()))?;
    Ok(raw)
}

/// Read at most [`MAX_VERIFIER_READ_BYTES`] bytes from a regular non-symlink file and validate
/// the pinned SHA-256 digest and JSON schema through [`QosVerifierConfig::from_bytes`].
pub(crate) fn load_verifier_config(
    path: &Path,
    expected_sha256: &str,
) -> Result<QosVerifierConfig, String> {
    let raw = read_bounded_verifier_bytes(path)?;
    QosVerifierConfig::from_bytes(&raw, expected_sha256).map_err(|error| error.to_string())
}

/// Validate rank-zero managed-QoS launch preconditions and load the pinned verifier when enabled.
/// Returns `Ok(None)` when neither verifier flag is set so unmanaged serving stays unchanged.
pub(crate) fn prepare_run(
    args: &cli::Run,
    bind: SocketAddr,
) -> Result<Option<QosVerifierConfig>, String> {
    let (path, sha256) = match (&args.qos_verifier_file, &args.qos_verifier_sha256) {
        (None, None) => return Ok(None),
        (Some(path), Some(sha256)) => (path.as_path(), sha256.as_str()),
        _ => {
            return Err(
                "--qos-verifier-file and --qos-verifier-sha256 must be provided together".into(),
            );
        }
    };
    if args.rank.is_some_and(|rank| rank != 0) {
        return Err("signed QoS verifier options apply only to rank zero".into());
    }
    if args.core.is_none() {
        return Err("rank zero requires a core".into());
    }
    if args.stage_only {
        return Err("signed QoS verifier options cannot be used with --stage-only".into());
    }
    if !bind.ip().to_canonical().is_loopback() {
        return Err(format!(
            "signed QoS requires a loopback listener address (127.0.0.0/8 or ::1), got {bind}"
        ));
    }
    if let Some(admin_bind) = args.admin_bind {
        if !admin_bind.ip().to_canonical().is_loopback() {
            return Err(format!(
                "signed QoS --admin-bind requires a loopback address (127.0.0.0/8 or ::1), got {admin_bind}"
            ));
        }
        if same_canonical_socket(admin_bind, bind) {
            return Err(format!(
                "signed QoS listener ({bind}) cannot share a socket with --admin-bind ({admin_bind})"
            ));
        }
        if args.admin_api_key_file.is_none() {
            return Err("signed QoS with --admin-bind requires --admin-api-key-file".into());
        }
    }
    load_verifier_config(path, sha256).map(Some)
}

/// Validate Orbit rank-zero launch options before issuing a signed controller grant.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn validate_orbit_run(run: &cli::OrbitRun) -> Result<(), String> {
    let (path, sha256) = match (&run.qos_verifier_file, &run.qos_verifier_sha256) {
        (None, None) => return Ok(()),
        (Some(path), Some(sha256)) => (path.as_path(), sha256.as_str()),
        _ => {
            return Err(
                "--qos-verifier-file and --qos-verifier-sha256 must be provided together".into(),
            );
        }
    };
    let path_str = path
        .to_str()
        .ok_or_else(|| "QoS verifier file path must be valid UTF-8".to_owned())?;
    cli::qos_verifier_file(path_str)?;
    cli::qos_verifier_sha256(sha256)?;
    if let Some(host) = run.host
        && !host.to_canonical().is_loopback()
    {
        return Err(format!(
            "signed QoS requires a loopback --host address (127.0.0.0/8 or ::1), got {host}"
        ));
    }
    if let Some(admin_bind) = run.admin_bind {
        if !admin_bind.ip().to_canonical().is_loopback() {
            return Err(format!(
                "signed QoS --admin-bind requires a loopback address (127.0.0.0/8 or ::1), got {admin_bind}"
            ));
        }
        let effective_bind = SocketAddr::new(
            run.host.unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST)),
            run.port.unwrap_or(8000),
        );
        if same_canonical_socket(admin_bind, effective_bind) {
            return Err(format!(
                "signed QoS listener ({effective_bind}) cannot share a socket with --admin-bind ({admin_bind})"
            ));
        }
        if run.admin_api_key_file.is_none() {
            return Err("signed QoS with --admin-bind requires --admin-api-key-file".into());
        }
    }
    Ok(())
}

/// Return whether mDNS advertisement may run. Signed QoS disables automatic advertisement even
/// when host configuration enables it.
pub(crate) fn effective_advertise(
    no_advertise: bool,
    qos_verifier: Option<&QosVerifierConfig>,
) -> bool {
    !no_advertise && qos_verifier.is_none()
}

/// Assign the validated verifier onto `ServerConfig` out of band from core JSON metadata.
pub(crate) fn apply_server_config(
    server: &mut ServerConfig,
    verifier: Option<QosVerifierConfig>,
) -> Result<(), String> {
    match verifier {
        Some(verifier) => {
            if !server.bind.ip().to_canonical().is_loopback() {
                return Err(format!(
                    "signed QoS requires a loopback listener address (127.0.0.0/8 or ::1), got {}",
                    server.bind
                ));
            }
            if let Some(admin_bind) = server.admin_bind {
                if !admin_bind.ip().to_canonical().is_loopback() {
                    return Err(format!(
                        "signed QoS --admin-bind requires a loopback address (127.0.0.0/8 or ::1), got {admin_bind}"
                    ));
                }
                if same_canonical_socket(admin_bind, server.bind) {
                    return Err(format!(
                        "signed QoS listener ({}) cannot share a socket with --admin-bind ({admin_bind})",
                        server.bind
                    ));
                }
                if server.admin_api_key.as_deref().is_none_or(str::is_empty) {
                    return Err(
                        "signed QoS with --admin-bind requires --admin-api-key-file".into(),
                    );
                }
            }
            server.qos_verifier = Some(verifier);
        }
        None => {
            server.qos_verifier = None;
        }
    }
    Ok(())
}

#[cfg(test)]
mod qos_managed_tests {
    use super::*;
    use std::path::PathBuf;

    use clap::{CommandFactory, FromArgMatches, Parser};
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use sha2::{Digest, Sha256};

    use crate::config::Configuration;

    fn base64url_no_pad(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        let mut chunks = bytes.chunks_exact(3);
        for chunk in &mut chunks {
            let n = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push(TABLE[(n & 0x3f) as usize] as char);
        }
        let rem = chunks.remainder();
        if rem.len() == 1 {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        } else if rem.len() == 2 {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        }
        out
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut out = String::with_capacity(64);
        for byte in digest {
            use std::fmt::Write;
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    fn synthetic_verifier_json(vip_slots: usize) -> Vec<u8> {
        let pair = Ed25519KeyPair::from_seed_unchecked(&[7u8; 32]).unwrap();
        let pub_b64 = base64url_no_pad(pair.public_key().as_ref());
        serde_json::to_vec(&serde_json::json!({
            "v": 1,
            "public_key": pub_b64,
            "targets": {
                "deepseek-v4.1-flash": "flash",
                "DeepSeek-V4.1-Flash-1017-Uncensored": "flash-warmind"
            },
            "vip_slots": vip_slots
        }))
        .unwrap()
    }

    fn write_verifier(dir: &Path, name: &str, bytes: &[u8]) -> (PathBuf, String) {
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        (path, sha256_hex(bytes))
    }

    fn parse_run_with_config(config_toml: &str, args: &[&str]) -> (Configuration, cli::Run) {
        let config = Configuration::parse(config_toml).unwrap();
        let matches = cli::Cli::command().try_get_matches_from(args).unwrap();
        let mut parsed = cli::Cli::from_arg_matches(&matches).unwrap();
        config
            .apply(&mut parsed, &matches, Path::new("/home/test"))
            .unwrap();
        let cli::Command::Run(run) = parsed.command else {
            panic!("expected run");
        };
        (config, *run)
    }

    fn parse_orbit_run(args: &[&str]) -> cli::OrbitRun {
        let parsed = cli::Cli::try_parse_from(args).unwrap();
        let cli::Command::Orbit(orbit) = parsed.command else {
            panic!("expected orbit");
        };
        let cli::OrbitCommand::Run(run) = orbit.command else {
            panic!("expected orbit run");
        };
        *run
    }

    #[test]
    fn qos_verifier_loads_and_reaches_server_config_on_canonical_loopback() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = synthetic_verifier_json(2);
        let (path, sha) = write_verifier(temp.path(), "verifier.json", &bytes);
        let path_str = path.to_str().unwrap();

        // Canonical loopback addresses include IPv4-mapped IPv6 `[::ffff:127.0.0.1]`.
        for host in ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"] {
            let (cfg, run) = parse_run_with_config(
                "[server]\nadvertise = true\napi_key = \"backend-secret\"\n",
                &[
                    "flare",
                    "run",
                    "core.safetensors",
                    "--host",
                    host,
                    "--port",
                    "8123",
                    "--qos-verifier-file",
                    path_str,
                    "--qos-verifier-sha256",
                    &sha,
                ],
            );
            assert_eq!(
                cfg.api_key(run.api_key_file.as_deref()).unwrap(),
                "backend-secret"
            );
            let bind = run.bind_address();
            let verifier = prepare_run(&run, bind).unwrap().expect("verifier loaded");
            assert_eq!(verifier.vip_slots(), 2);
            assert_eq!(
                verifier
                    .targets()
                    .get("deepseek-v4.1-flash")
                    .map(String::as_str),
                Some("flash")
            );
            assert_eq!(
                verifier
                    .targets()
                    .get("DeepSeek-V4.1-Flash-1017-Uncensored")
                    .map(String::as_str),
                Some("flash-warmind")
            );
            // Signed QoS suppresses mDNS broadcast even when host config enables advertisement.
            assert!(!effective_advertise(run.no_advertise, Some(&verifier)));

            let mut server = ServerConfig {
                bind,
                ..ServerConfig::default()
            };
            assert!(server.qos_verifier.is_none());
            apply_server_config(&mut server, Some(verifier.clone())).unwrap();
            assert_eq!(server.qos_verifier, Some(verifier));
        }

        // Unmanaged startup preserves existing defaults and advertisement behavior.
        let (_, unmanaged) = parse_run_with_config(
            "[server]\nadvertise = true\n",
            &["flare", "run", "core.safetensors"],
        );
        let verifier = prepare_run(&unmanaged, unmanaged.bind_address()).unwrap();
        assert!(verifier.is_none());
        assert!(effective_advertise(unmanaged.no_advertise, verifier.as_ref()));
        let mut server = ServerConfig::default();
        apply_server_config(&mut server, verifier).unwrap();
        assert!(server.qos_verifier.is_none());
    }

    #[test]
    fn qos_verifier_rejects_non_loopback_endpoints_from_cli_config_or_server_config() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = synthetic_verifier_json(1);
        let (path, sha) = write_verifier(temp.path(), "verifier.json", &bytes);
        let path_str = path.to_str().unwrap();

        for host in [
            "0.0.0.0",
            "::",
            "192.168.1.50",
            "10.0.0.2",
            "::ffff:192.168.1.50",
        ] {
            let (_, run) = parse_run_with_config(
                "",
                &[
                    "flare",
                    "run",
                    "core.safetensors",
                    "--host",
                    host,
                    "--qos-verifier-file",
                    path_str,
                    "--qos-verifier-sha256",
                    &sha,
                ],
            );
            let err = prepare_run(&run, run.bind_address()).unwrap_err();
            assert!(err.contains("loopback"), "{host}: {err}");
        }

        // Host config `[server] host = "0.0.0.0"` is rejected unless overridden by loopback flag.
        let (_, from_cfg) = parse_run_with_config(
            "[server]\nhost = \"0.0.0.0\"\n",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        assert!(prepare_run(&from_cfg, from_cfg.bind_address()).is_err());

        let (_, overridden) = parse_run_with_config(
            "[server]\nhost = \"0.0.0.0\"\n",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "127.0.0.1",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        let verifier = prepare_run(&overridden, overridden.bind_address())
            .unwrap()
            .unwrap();

        // Defense in depth: apply_server_config refuses non-loopback ServerConfig::bind.
        let mut server = ServerConfig {
            bind: "0.0.0.0:8000".parse().unwrap(),
            ..ServerConfig::default()
        };
        assert!(apply_server_config(&mut server, Some(verifier)).is_err());
        assert!(server.qos_verifier.is_none());
    }

    #[test]
    fn qos_verifier_reads_bounded_bytes_and_rejects_symlinks_or_non_regular_files() {
        let temp = tempfile::tempdir().unwrap();
        let valid_bytes = synthetic_verifier_json(1);
        let (valid_path, valid_sha) = write_verifier(temp.path(), "valid.json", &valid_bytes);

        // Exact 64 KiB boundary succeeds when SHA-256 matches.
        let mut padded = valid_bytes.clone();
        padded.resize(64 * 1024, b' ');
        let (boundary_path, boundary_sha) =
            write_verifier(temp.path(), "boundary-64k.json", &padded);
        let loaded = load_verifier_config(&boundary_path, &boundary_sha).unwrap();
        assert_eq!(loaded.vip_slots(), 1);

        // 65,537 bytes and 1 MiB files are capped at 65,537 read bytes and fail closed.
        let mut over_by_one = valid_bytes.clone();
        over_by_one.resize(MAX_VERIFIER_READ_BYTES, b' ');
        let (over_path, over_sha) = write_verifier(temp.path(), "over-1.json", &over_by_one);
        assert_eq!(
            read_bounded_verifier_bytes(&over_path).unwrap().len(),
            MAX_VERIFIER_READ_BYTES
        );
        assert!(load_verifier_config(&over_path, &over_sha).is_err());

        let big = vec![b' '; 1024 * 1024];
        let (big_path, big_sha) = write_verifier(temp.path(), "big-1m.json", &big);
        assert_eq!(
            read_bounded_verifier_bytes(&big_path).unwrap().len(),
            MAX_VERIFIER_READ_BYTES
        );
        assert!(load_verifier_config(&big_path, &big_sha).is_err());

        // Missing file, directory, empty file, digest mismatch, and duplicate JSON keys fail.
        assert!(load_verifier_config(&temp.path().join("absent.json"), &valid_sha).is_err());
        assert!(load_verifier_config(temp.path(), &valid_sha).is_err());

        let (empty_path, empty_sha) = write_verifier(temp.path(), "empty.json", b"");
        assert!(load_verifier_config(&empty_path, &empty_sha).is_err());

        let wrong_sha = "f".repeat(64);
        assert!(load_verifier_config(&valid_path, &wrong_sha).is_err());
        assert!(load_verifier_config(&valid_path, &valid_sha.to_uppercase()).is_err());

        let dup_json = format!(
            "{{\"v\":1,\"v\":1,\"public_key\":\"{}\",\"targets\":{{\"a\":\"b\"}},\"vip_slots\":1}}",
            base64url_no_pad(
                Ed25519KeyPair::from_seed_unchecked(&[7u8; 32])
                    .unwrap()
                    .public_key()
                    .as_ref()
            )
        );
        let (dup_path, dup_sha) = write_verifier(temp.path(), "dup.json", dup_json.as_bytes());
        assert!(load_verifier_config(&dup_path, &dup_sha).is_err());

        #[cfg(unix)]
        {
            // O_NOFOLLOW rejects symlinks pointing to even a valid regular verifier file.
            let symlink = temp.path().join("verifier-link.json");
            std::os::unix::fs::symlink(&valid_path, &symlink).unwrap();
            let err = load_verifier_config(&symlink, &valid_sha).unwrap_err();
            assert!(
                err.contains("symbolic link") || err.contains("symlink"),
                "expected symlink rejection, got: {err}"
            );

            let fifo = temp.path().join("verifier.fifo");
            let c_path = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
            // SAFETY: c_path is a valid NUL-terminated path in an owned temp directory.
            assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
            let err = load_verifier_config(&fifo, &valid_sha).unwrap_err();
            assert!(err.contains("regular file"), "{err}");
        }
    }

    #[test]
    fn qos_admin_bind_startup_guards_enforce_distinct_loopback_and_admin_key() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = synthetic_verifier_json(1);
        let (path, sha) = write_verifier(temp.path(), "verifier.json", &bytes);
        let path_str = path.to_str().unwrap();
        let admin_key_path = temp.path().join("admin.key");
        fs::write(&admin_key_path, "super-secret-admin-key\n").unwrap();
        let admin_key_str = admin_key_path.to_str().unwrap();

        // 1. --admin-bind without --admin-api-key-file fails closed.
        let (_, no_key) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--admin-bind",
                "127.0.0.1:8001",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        let err = prepare_run(&no_key, no_key.bind_address()).unwrap_err();
        assert!(err.contains("--admin-api-key-file"), "{err}");

        // 2. --admin-bind sharing exact socket with main QoS listener fails closed.
        let (_, same_sock) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--admin-bind",
                "127.0.0.1:8000",
                "--admin-api-key-file",
                admin_key_str,
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        let err = prepare_run(&same_sock, same_sock.bind_address()).unwrap_err();
        assert!(err.contains("cannot share a socket"), "{err}");

        // 3. Canonical IPv4-mapped IPv6 collision ([::ffff:127.0.0.1]:8000 vs 127.0.0.1:8000) fails closed.
        let (_, mapped_collision) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "::ffff:127.0.0.1",
                "--port",
                "8000",
                "--admin-bind",
                "127.0.0.1:8000",
                "--admin-api-key-file",
                admin_key_str,
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        let err = prepare_run(&mapped_collision, mapped_collision.bind_address()).unwrap_err();
        assert!(err.contains("cannot share a socket"), "{err}");

        // 4. Distinct loopback --admin-bind WITH --admin-api-key-file succeeds.
        let (_, valid_sep) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--admin-bind",
                "127.0.0.1:8001",
                "--admin-api-key-file",
                admin_key_str,
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        let verifier = prepare_run(&valid_sep, valid_sep.bind_address())
            .unwrap()
            .expect("distinct loopback admin_bind + admin_api_key_file must succeed");

        // Defense in depth in apply_server_config: rejects missing admin_api_key or socket collision.
        let mut server_no_key = ServerConfig {
            bind: "127.0.0.1:8000".parse().unwrap(),
            admin_bind: Some("127.0.0.1:8001".parse().unwrap()),
            allow_unauthenticated_admin: true,
            ..ServerConfig::default()
        };
        assert!(apply_server_config(&mut server_no_key, Some(verifier.clone())).is_err());
        assert!(server_no_key.qos_verifier.is_none());

        let mut server_same = ServerConfig {
            bind: "[::ffff:127.0.0.1]:8000".parse().unwrap(),
            admin_bind: Some("127.0.0.1:8000".parse().unwrap()),
            admin_api_key: Some("secret".into()),
            ..ServerConfig::default()
        };
        assert!(apply_server_config(&mut server_same, Some(verifier.clone())).is_err());

        let mut server_ok = ServerConfig {
            bind: "127.0.0.1:8000".parse().unwrap(),
            admin_bind: Some("127.0.0.1:8001".parse().unwrap()),
            admin_api_key: Some("secret".into()),
            ..ServerConfig::default()
        };
        apply_server_config(&mut server_ok, Some(verifier)).unwrap();
        assert!(server_ok.qos_verifier.is_some());

        // 5. Orbit validation enforces the same --admin-bind + --admin-api-key-file guards.
        let orbit_no_key = parse_orbit_run(&[
            "flare",
            "orbit",
            "run",
            "core.safetensors",
            "--admin-bind",
            "127.0.0.1:8001",
            "--qos-verifier-file",
            path_str,
            "--qos-verifier-sha256",
            &sha,
        ]);
        assert!(
            validate_orbit_run(&orbit_no_key)
                .unwrap_err()
                .contains("--admin-api-key-file")
        );

        let orbit_same = parse_orbit_run(&[
            "flare",
            "orbit",
            "run",
            "core.safetensors",
            "--admin-bind",
            "127.0.0.1:8000",
            "--admin-api-key-file",
            admin_key_str,
            "--qos-verifier-file",
            path_str,
            "--qos-verifier-sha256",
            &sha,
        ]);
        assert!(
            validate_orbit_run(&orbit_same)
                .unwrap_err()
                .contains("cannot share a socket")
        );

        let orbit_ok = parse_orbit_run(&[
            "flare",
            "orbit",
            "run",
            "core.safetensors",
            "--host",
            "::ffff:127.0.0.1",
            "--port",
            "8000",
            "--admin-bind",
            "127.0.0.1:8001",
            "--admin-api-key-file",
            admin_key_str,
            "--qos-verifier-file",
            path_str,
            "--qos-verifier-sha256",
            &sha,
        ]);
        assert!(validate_orbit_run(&orbit_ok).is_ok());

        // 6. Dual `:0` ephemeral binds pass pre-bind checks in prepare_run, validate_orbit_run,
        //    and apply_server_config so the OS assigns distinct ports and post-bind checks enforce separation.
        assert!(!same_canonical_socket(
            "127.0.0.1:0".parse().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
        ));
        assert!(!same_canonical_socket(
            "[::ffff:127.0.0.1]:0".parse().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
        ));
        for host in ["127.0.0.1", "::ffff:127.0.0.1"] {
            let (_, dual_zero) = parse_run_with_config(
                "",
                &[
                    "flare",
                    "run",
                    "core.safetensors",
                    "--host",
                    host,
                    "--port",
                    "0",
                    "--admin-bind",
                    "127.0.0.1:0",
                    "--admin-api-key-file",
                    admin_key_str,
                    "--qos-verifier-file",
                    path_str,
                    "--qos-verifier-sha256",
                    &sha,
                ],
            );
            let verifier_zero = prepare_run(&dual_zero, dual_zero.bind_address())
                .unwrap()
                .expect("dual :0 ephemeral binds must pass prepare_run");
            let mut server_zero = ServerConfig {
                bind: dual_zero.bind_address(),
                admin_bind: Some("127.0.0.1:0".parse().unwrap()),
                admin_api_key: Some("secret".into()),
                ..ServerConfig::default()
            };
            apply_server_config(&mut server_zero, Some(verifier_zero)).unwrap();
            assert!(server_zero.qos_verifier.is_some());
        }
        let orbit_dual_zero = parse_orbit_run(&[
            "flare",
            "orbit",
            "run",
            "core.safetensors",
            "--host",
            "::ffff:127.0.0.1",
            "--port",
            "0",
            "--admin-bind",
            "127.0.0.1:0",
            "--admin-api-key-file",
            admin_key_str,
            "--qos-verifier-file",
            path_str,
            "--qos-verifier-sha256",
            &sha,
        ]);
        assert!(validate_orbit_run(&orbit_dual_zero).is_ok());
    }

    #[test]
    fn qos_launcher_guards_allow_private_head_with_aliases_and_reject_guests_and_stage_only() {
        let temp = tempfile::tempdir().unwrap();
        let bytes = synthetic_verifier_json(1);
        let (path, sha) = write_verifier(temp.path(), "verifier.json", &bytes);
        let path_str = path.to_str().unwrap();

        // Supported: single-host local with locked --model-alias bindings preserved.
        let (_, local_aliased) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214=steering_scale=0.0",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        assert!(
            prepare_run(&local_aliased, local_aliased.bind_address())
                .unwrap()
                .is_some()
        );

        // Supported: multi-host rank zero via explicit rendezvous (and prestaged) on loopback HTTP.
        for extra in [
            vec!["--rank", "0", "--rendezvous", "10.0.0.1:29800"],
            vec!["--rank", "0", "--rendezvous", "10.0.0.1:29800", "--prestaged"],
            vec!["--hosts", "peer1,peer2,peer3"],
            vec![
                "--rank",
                "0",
                "--rendezvous",
                "10.0.0.1:29800",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214=steering_scale=0.0",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0",
            ],
        ] {
            let mut argv = vec![
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "127.0.0.1",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ];
            argv.extend(extra);
            let (_, head) = parse_run_with_config("", &argv);
            let verifier = prepare_run(&head, head.bind_address())
                .unwrap()
                .expect("loopback rank zero must be allowed");
            assert!(!effective_advertise(head.no_advertise, Some(&verifier)));
            assert!(
                !head
                    .rank_options()
                    .iter()
                    .any(|arg| arg.contains("qos-verifier") || arg.contains("model-alias"))
            );
        }

        // Rejected: peer/guest ranks (rank != 0), --stage-only, and non-loopback rank zero.
        let (_, guest) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "--rank",
                "1",
                "--rendezvous",
                "10.0.0.1:29800",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        assert!(
            prepare_run(&guest, guest.bind_address())
                .unwrap_err()
                .contains("rank zero")
        );

        let (_, stage_only) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--hosts",
                "peer1,peer2",
                "--stage-only",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        assert!(
            prepare_run(&stage_only, stage_only.bind_address())
                .unwrap_err()
                .contains("--stage-only")
        );

        let (_, public_head) = parse_run_with_config(
            "",
            &[
                "flare",
                "run",
                "core.safetensors",
                "--host",
                "0.0.0.0",
                "--rank",
                "0",
                "--rendezvous",
                "10.0.0.1:29800",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214=steering_scale=0.0",
                "--model-alias",
                "DeepSeek-V4.1-Flash-1214-Uncensored=steering_scale=1.0",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        );
        assert!(
            prepare_run(&public_head, public_head.bind_address())
                .unwrap_err()
                .contains("loopback")
        );

        // Programmatic half-paired struct also fails closed.
        let (_, mut half) = parse_run_with_config("", &["flare", "run", "core.safetensors"]);
        half.qos_verifier_file = Some(path.clone());
        assert!(prepare_run(&half, half.bind_address()).is_err());

        // Orbit validation allows loopback or omitted --host, rejects non-loopback --host.
        for ok_args in [
            vec![
                "flare",
                "orbit",
                "run",
                "core.safetensors",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
            vec![
                "flare",
                "orbit",
                "run",
                "core.safetensors",
                "--host",
                "::1",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
            vec![
                "flare",
                "orbit",
                "run",
                "core.safetensors",
                "--host",
                "::ffff:127.0.0.1",
                "--qos-verifier-file",
                path_str,
                "--qos-verifier-sha256",
                &sha,
            ],
        ] {
            let orbit = parse_orbit_run(&ok_args);
            assert!(validate_orbit_run(&orbit).is_ok());
        }

        let bad_orbit = parse_orbit_run(&[
            "flare",
            "orbit",
            "run",
            "core.safetensors",
            "--host",
            "0.0.0.0",
            "--qos-verifier-file",
            path_str,
            "--qos-verifier-sha256",
            &sha,
        ]);
        assert!(
            validate_orbit_run(&bad_orbit)
                .unwrap_err()
                .contains("loopback")
        );
    }
}
