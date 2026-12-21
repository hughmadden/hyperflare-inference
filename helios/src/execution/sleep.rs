/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic GPU virtual memory sleep and wake control contracts.

use crate::{AdmissionError, Error, Result};

/// Physical backing retention policy while the server is sleeping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum SleepLevel {
    /// Copy fixed device weight slabs to host RAM and release GPU physical handles.
    Level1 = 1,
    /// Release GPU physical handles without host-RAM weight copies and reload from local core files on wake.
    Level2 = 2,
}

impl SleepLevel {
    pub fn from_u8(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Level1),
            2 => Ok(Self::Level2),
            _ => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported sleep level {value}; expected 1 or 2"),
            )),
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Physical GPU memory transition metrics reported after entering sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepOutcome {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
}

/// Physical GPU memory transition metrics reported after waking from sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct WakeOutcome {
    pub restored_bytes: u64,
}

/// Current hibernation state of a serving runtime's VMM physical allocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct SleepStatus {
    pub is_sleeping: bool,
    pub level: Option<u8>,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
}

/// Result of resetting unpinned GPU prefix-cache checkpoints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub struct CacheResetReport {
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
    pub evicted_snapshots: usize,
    pub remaining_checkpoints: usize,
}

/// Sleep level policy for automatic idle sleep (`auto` selects level 2 on integrated GPUs and
/// level 1 on discrete GPUs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IdleSleepLevel {
    #[default]
    Auto,
    Level1,
    Level2,
}

impl IdleSleepLevel {
    pub fn resolve(self, default_level: SleepLevel) -> SleepLevel {
        match self {
            Self::Auto => default_level,
            Self::Level1 => SleepLevel::Level1,
            Self::Level2 => SleepLevel::Level2,
        }
    }
}

impl std::fmt::Display for IdleSleepLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Level1 => f.write_str("1"),
            Self::Level2 => f.write_str("2"),
        }
    }
}

impl std::str::FromStr for IdleSleepLevel {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "1" => Ok(Self::Level1),
            "2" => Ok(Self::Level2),
            other => Err(format!(
                "invalid idle sleep level {other:?}: expected 1, 2, or auto"
            )),
        }
    }
}

/// Parse `off` or a positive whole-second idle-sleep duration (`s`, `m`, `h`, or bare seconds).
pub fn parse_sleep_on_idle(text: &str) -> std::result::Result<std::time::Duration, String> {
    let text = text.trim();
    if text == "off" {
        return Ok(std::time::Duration::ZERO);
    }
    let err = || {
        "sleep_on_idle must be off or a positive whole-second duration of at least 1s (such as 5m or 300s)".to_owned()
    };
    let (number, scale) = [("s", 1.0), ("m", 60.0), ("h", 3600.0)]
        .into_iter()
        .find_map(|(suffix, scale)| text.strip_suffix(suffix).map(|n| (n, scale)))
        .unwrap_or((text, 1.0));
    let raw = number.parse::<f64>().map_err(|_| err())?;
    let seconds = raw * scale;
    if !(seconds.is_finite()
        && seconds >= 1.0
        && seconds < (1u64 << 63) as f64
        && seconds.fract() == 0.0)
    {
        return Err(err());
    }
    Ok(std::time::Duration::from_secs(seconds as u64))
}

/// Controls zero-recapture VMM physical memory release and re-backing across fixed virtual addresses.
pub trait SleepController: Send + Sync {
    /// Validate that every rank can enter `level` without mutating any allocation or worker state.
    fn validate(&self, level: SleepLevel) -> Result<()>;

    /// Return the current sleep state.
    fn status(&self) -> SleepStatus;

    /// Preferred sleep level for this hardware topology (`Level2` on unified-memory integrated
    /// GPUs, `Level1` on discrete GPUs).
    fn default_sleep_level(&self) -> SleepLevel {
        SleepLevel::Level1
    }

    /// Pause background workers, synchronize contexts, and release unpinned VMM physical backing.
    /// Callers must drain all active requests, executor streams, and GPU prefix cache references first.
    fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome>;

    /// Recreate VMM physical backing, restore multi-VA aliases, P2P access, and weights, and restart workers.
    fn wake(&self) -> Result<WakeOutcome>;

    /// Returns true when `wake()` defers `Execution.tuning_graphs` replay to a coordinated
    /// multi-host `TUNE`/`TUNED` step after every rank finishes VMM remap and channel startup.
    fn defers_wake_tuning(&self) -> bool {
        false
    }

    /// Returns true when a failed wake left an unconfirmed CUDA stream running on any managed rank.
    /// Callers must treat teardown as undrained and retain GPU and host resources until process exit.
    fn has_undrained_work(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parse_sleep_on_idle_accepts_off_and_whole_seconds_and_rejects_subsecond() {
        assert_eq!(parse_sleep_on_idle("off").unwrap(), Duration::ZERO);
        assert_eq!(parse_sleep_on_idle(" off ").unwrap(), Duration::ZERO);
        assert_eq!(parse_sleep_on_idle("1s").unwrap(), Duration::from_secs(1));
        assert_eq!(parse_sleep_on_idle("60").unwrap(), Duration::from_secs(60));
        assert_eq!(parse_sleep_on_idle("5m").unwrap(), Duration::from_secs(300));
        assert_eq!(parse_sleep_on_idle("1.5m").unwrap(), Duration::from_secs(90));
        assert_eq!(parse_sleep_on_idle("2h").unwrap(), Duration::from_secs(7200));

        for bad in [
            "0",
            "0s",
            "-5s",
            "500ms",
            "1000ms",
            "0.5s",
            "1.5s",
            "9223372036854775808s",
            "1e20s",
            "on",
            "NaN",
            "inf",
            "",
        ] {
            let err = parse_sleep_on_idle(bad).unwrap_err();
            assert!(
                err.contains("sleep_on_idle"),
                "expected sleep-specific error for {bad:?}, got {err:?}"
            );
        }
    }
}
