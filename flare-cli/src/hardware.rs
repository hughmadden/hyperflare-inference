//! Terminal launcher hardware discovery.
pub use flare::hardware::detect;
use flare_helios::runtime_core::{DeviceCapability, MemorySnapshot, NativeResources, host_ram_bytes};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::Path,
    process::Stdio,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// Pre-context device capabilities and host RAM observed inside a short-lived probe process.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbedCapabilities {
    pub devices: Vec<DeviceCapability>,
    pub host_ram: Option<MemorySnapshot>,
    /// Driver or NVML probe error when device discovery failed, distinct from an empty mask.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
}

/// Probe pre-context device capabilities and host RAM in the current process.
/// Intended for the hidden `device-capabilities` subprocess so neither NVML background threads nor
/// early `cuInit(0)` driver state enter the parent launcher before `environment::configure`.
pub fn probe_capabilities(ordinals: &[i32]) -> ProbedCapabilities {
    let (devices, probe_error) = match NativeResources::visible_device_capabilities(ordinals) {
        Ok(devices) => (devices, None),
        Err(err) => (Vec::new(), Some(err.to_string())),
    };
    ProbedCapabilities {
        devices,
        host_ram: host_ram_bytes(),
        probe_error,
    }
}

/// Keep NVML's background threads out of the process that sets CUDA visibility.
pub fn detect_isolated(count: usize) -> Result<String> {
    let output = std::process::Command::new(std::env::current_exe()?)
        .arg("hardware-revision")
        .arg(count.to_string())
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "hardware detection failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

/// Keep NVML's background threads and any fallback `cuInit(0)` driver state out of the launcher
/// process before `environment::configure` finalizes `CUDA_VISIBLE_DEVICES`.
pub fn probe_capabilities_isolated(ordinals: &[i32]) -> Result<ProbedCapabilities> {
    probe_capabilities_with_exe(&std::env::current_exe()?, ordinals, PROBE_TIMEOUT)
}

fn probe_capabilities_with_exe(
    executable: &Path,
    ordinals: &[i32],
    timeout: Duration,
) -> Result<ProbedCapabilities> {
    let mut command = std::process::Command::new(executable);
    command
        .arg("device-capabilities")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for ordinal in ordinals {
        command.arg(ordinal.to_string());
    }
    let mut child = command.spawn()?;
    let mut stdout = child.stdout.take().ok_or("missing probe stdout pipe")?;
    let mut stderr = child.stderr.take().ok_or("missing probe stderr pipe")?;
    let (status, stdout_bytes, stderr_bytes) = std::thread::scope(|scope| {
        let out_reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout.read_to_end(&mut buf);
            buf
        });
        let err_reader = scope.spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr.read_to_end(&mut buf);
            buf
        });
        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(Some(status)),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Ok(None);
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(err);
                }
            }
        };
        let out = out_reader.join().unwrap_or_default();
        let err = err_reader.join().unwrap_or_default();
        (status, out, err)
    });
    let Some(status) = status? else {
        return Err(format!(
            "device capability detection timed out after {}s",
            timeout.as_secs_f64()
        )
        .into());
    };
    if !status.success() {
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        let detail = stderr.trim();
        let reason = if detail.is_empty() {
            status.to_string()
        } else {
            detail.to_owned()
        };
        return Err(format!("device capability detection failed: {reason}").into());
    }
    Ok(serde_json::from_slice(&stdout_bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probed_capabilities_round_trip_json() {
        let sample = ProbedCapabilities {
            devices: vec![DeviceCapability {
                architecture: [12, 1],
                integrated: true,
                memory: MemorySnapshot {
                    free: 112 << 30,
                    total: 128 << 30,
                },
                multi_processor_count: Some(48),
                host_numa_node: None,
            }],
            host_ram: Some(MemorySnapshot {
                free: 112 << 30,
                total: 128 << 30,
            }),
            probe_error: None,
        };
        let encoded = serde_json::to_vec(&sample).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&encoded).unwrap();
        assert!(value.get("probe_error").is_none());
        let decoded: ProbedCapabilities = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, sample);

        let with_err = ProbedCapabilities {
            devices: Vec::new(),
            host_ram: sample.host_ram,
            probe_error: Some("cuInit failed".into()),
        };
        let decoded_err: ProbedCapabilities =
            serde_json::from_slice(&serde_json::to_vec(&with_err).unwrap()).unwrap();
        assert_eq!(decoded_err, with_err);
    }

    #[test]
    fn probe_capabilities_with_exe_reports_spawn_exit_json_and_timeout_errors() {
        let missing = probe_capabilities_with_exe(
            Path::new("/nonexistent-flare-probe-binary"),
            &[0],
            Duration::from_secs(1),
        );
        assert!(missing.is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let dir = tempfile::tempdir().unwrap();
            let write_script = |name: &str, body: &str| {
                let path = dir.path().join(name);
                std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
                path
            };

            let failing = write_script("fail.sh", "echo 'driver fault' >&2; exit 2");
            let err = probe_capabilities_with_exe(&failing, &[0], Duration::from_secs(5))
                .unwrap_err()
                .to_string();
            assert!(err.contains("driver fault"), "{err}");

            let bad_json = write_script("bad_json.sh", "printf 'not-json'");
            assert!(
                probe_capabilities_with_exe(&bad_json, &[0], Duration::from_secs(5)).is_err()
            );

            let hanging = write_script("hang.sh", "sleep 5");
            let timeout_err = probe_capabilities_with_exe(
                &hanging,
                &[0],
                Duration::from_millis(100),
            )
            .unwrap_err()
            .to_string();
            assert!(timeout_err.contains("timed out"), "{timeout_err}");
        }
    }
}
