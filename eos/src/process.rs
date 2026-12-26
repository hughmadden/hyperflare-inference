/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Process resource usage read from Linux procfs.

/// Process metrics available from the operating system. Unavailable sources are
/// omitted rather than reported as zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProcessMetrics {
    pub cpu_seconds: Option<f64>,
    pub resident_memory_bytes: Option<u64>,
    pub open_fds: Option<u64>,
    pub start_time_seconds: Option<f64>,
}

/// Parse a `proc_pid_status` field reported in `kB`, returning bytes.
///
/// The field must be the exact first whitespace token of a line, followed by a
/// `u64` count, the literal `kB`, and no further tokens.
pub fn parse_proc_status_kib_bytes(status: &str, field: &str) -> Option<u64> {
    for line in status.lines() {
        let mut tokens = line.split_whitespace();
        if tokens.next() != Some(field) {
            continue;
        }
        let kib = tokens.next()?.parse::<u64>().ok()?;
        if tokens.next()? != "kB" || tokens.next().is_some() {
            return None;
        }
        return kib.checked_mul(1024);
    }
    None
}

fn process_status_field_bytes(field: &str) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        parse_proc_status_kib_bytes(&status, field)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = field;
        None
    }
}

/// Swapped-out anonymous process memory in bytes from Linux `/proc/self/status` `VmSwap`.
pub fn process_vm_swap_bytes() -> Option<u64> {
    process_status_field_bytes("VmSwap:")
}

/// Locked process memory in bytes from Linux `/proc/self/status` `VmLck`.
pub fn process_vm_locked_bytes() -> Option<u64> {
    process_status_field_bytes("VmLck:")
}

/// Read the current process's resource usage. Non-Linux systems expose none of
/// the procfs-backed values.
pub fn process_metrics() -> ProcessMetrics {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `sysconf` is thread-safe and reads an OS configuration constant.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        read_procfs(
            std::path::Path::new("/proc"),
            u64::try_from(ticks).unwrap_or_default(),
            crate::page_size() as u64,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        ProcessMetrics::default()
    }
}

#[cfg(any(test, target_os = "linux"))]
#[derive(Clone, Copy)]
struct ProcStat {
    cpu_ticks: u64,
    start_ticks: u64,
    resident_pages: u64,
}

#[cfg(any(test, target_os = "linux"))]
fn parse_proc_stat(text: &str) -> Option<ProcStat> {
    // The command name may contain spaces and closing parentheses. The final
    // closing parenthesis terminates it, so fixed field positions remain valid.
    let open = text.find('(')?;
    let close = text.rfind(')')?;
    if close <= open {
        return None;
    }
    text[..open].trim().parse::<u32>().ok()?;
    let mut fields = text.get(close + 1..)?.split_whitespace();
    // The remainder starts at field 3. Fields 14, 15, 22, and 24 carry user
    // time, system time, start time, and resident pages respectively.
    let user_ticks = fields.nth(11)?.parse::<u64>().ok()?;
    let system_ticks = fields.next()?.parse::<u64>().ok()?;
    let start_ticks = fields.nth(6)?.parse::<u64>().ok()?;
    let resident_pages = fields.nth(1)?.parse::<i64>().ok()?.try_into().ok()?;
    Some(ProcStat {
        cpu_ticks: user_ticks.checked_add(system_ticks)?,
        start_ticks,
        resident_pages,
    })
}

#[cfg(any(test, target_os = "linux"))]
fn parse_boot_time(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? != "btime" {
            return None;
        }
        fields.next()?.parse().ok()
    })
}

#[cfg(any(test, target_os = "linux"))]
fn read_procfs(root: &std::path::Path, ticks_per_second: u64, page_size: u64) -> ProcessMetrics {
    let stat = std::fs::read(root.join("self/stat"))
        .ok()
        .and_then(|bytes| parse_proc_stat(&String::from_utf8_lossy(&bytes)));
    let timed = stat.filter(|_| ticks_per_second != 0);
    let start_time_seconds = timed.and_then(|stat| {
        let boot_time = parse_boot_time(&std::fs::read_to_string(root.join("stat")).ok()?)?;
        Some(boot_time as f64 + stat.start_ticks as f64 / ticks_per_second as f64)
    });
    ProcessMetrics {
        cpu_seconds: timed.map(|stat| stat.cpu_ticks as f64 / ticks_per_second as f64),
        resident_memory_bytes: stat
            .filter(|_| page_size != 0)
            .and_then(|stat| stat.resident_pages.checked_mul(page_size)),
        // Reading this directory allocates one descriptor for the iterator.
        // Exclude it to report descriptors held outside the scrape itself.
        open_fds: std::fs::read_dir(root.join("self/fd"))
            .ok()
            .and_then(|mut entries| {
                entries.try_fold(0u64, |count, entry| entry.ok().map(|_| count + 1))
            })
            .and_then(|count| count.checked_sub(1)),
        start_time_seconds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    struct Fixture {
        root: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let root = std::env::temp_dir().join(format!(
                "flare-eos-process-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir_all(root.join("self/fd")).unwrap();
            Self { root }
        }

        fn write_process_stat(&self) {
            std::fs::write(
                self.root.join("self/stat"),
                "123 (worker) name) S 1 2 3 4 5 6 7 8 9 10 250 50 16 17 18 19 20 21 500 23 7 25\n",
            )
            .unwrap();
        }

        fn write_descriptors(&self, names: &[&str]) {
            for name in names {
                std::fs::write(self.root.join("self/fd").join(name), "").unwrap();
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn procfs_fixture_produces_all_process_values() {
        let fixture = Fixture::new();
        fixture.write_process_stat();
        std::fs::write(fixture.root.join("stat"), "cpu 1 2 3\nbtime 1700000000\n").unwrap();
        // The fourth entry represents the descriptor used to read procfs.
        fixture.write_descriptors(&["0", "1", "2", "6"]);

        assert_eq!(
            read_procfs(&fixture.root, 100, 4096),
            ProcessMetrics {
                cpu_seconds: Some(3.0),
                resident_memory_bytes: Some(28_672),
                open_fds: Some(3),
                start_time_seconds: Some(1_700_000_005.0),
            }
        );
    }

    #[test]
    fn unavailable_procfs_sources_are_independent() {
        let fixture = Fixture::new();
        fixture.write_process_stat();
        fixture.write_descriptors(&["0"]);

        assert_eq!(
            read_procfs(&fixture.root, 100, 4096),
            ProcessMetrics {
                cpu_seconds: Some(3.0),
                resident_memory_bytes: Some(28_672),
                open_fds: Some(0),
                start_time_seconds: None,
            }
        );

        std::fs::remove_file(fixture.root.join("self/stat")).unwrap();
        assert_eq!(
            read_procfs(&fixture.root, 100, 4096),
            ProcessMetrics {
                open_fds: Some(0),
                ..ProcessMetrics::default()
            }
        );
        assert_eq!(
            read_procfs(&fixture.root.join("absent"), 100, 4096),
            ProcessMetrics::default()
        );
    }

    #[test]
    fn malformed_process_stat_is_rejected() {
        let valid = "123 (worker) S 1 2 3 4 5 6 7 8 9 10 250 50 16 17 18 19 20 21 500 23 7 25";
        assert!(parse_proc_stat(valid).is_some());
        for invalid in [
            "123 (unterminated S 1 2 3",
            "pid (worker) S 1 2 3",
            "123 (worker) S 1 2 3",
            &valid.replace("250", "invalid"),
            &valid.replace(" 7 25", " -7 25"),
        ] {
            assert!(parse_proc_stat(invalid).is_none(), "accepted {invalid}");
        }
        assert_eq!(parse_boot_time("cpu 1\nbtime invalid\n"), None);
        assert_eq!(parse_boot_time("cpu 1\n"), None);
    }

    #[test]
    fn proc_status_kib_fields_parse_valid_zero_missing_malformed_and_overflow() {
        let status = "Name:\tworker\nVmSwap:\t         256 kB\nVmLck:\t0 kB\n";
        assert_eq!(parse_proc_status_kib_bytes(status, "VmSwap:"), Some(256 * 1024));
        assert_eq!(parse_proc_status_kib_bytes(status, "VmLck:"), Some(0));
        assert_eq!(parse_proc_status_kib_bytes(status, "VmRSS:"), None);
        for malformed in [
            "VmSwap: 256 MB\n",
            "VmSwap: 256 kB extra\n",
            "VmSwap: bogus kB\n",
            "VmSwap: 256\n",
            "XVmSwap: 256 kB\n",
            "VmSwap 256 kB\n",
        ] {
            assert_eq!(
                parse_proc_status_kib_bytes(malformed, "VmSwap:"),
                None,
                "accepted {malformed:?}"
            );
        }
        let overflow = format!("VmSwap: {} kB\n", u64::MAX);
        assert_eq!(parse_proc_status_kib_bytes(&overflow, "VmSwap:"), None);
        let boundary_kib = u64::MAX / 1024;
        let exact = format!("VmSwap: {boundary_kib} kB\n");
        assert_eq!(
            parse_proc_status_kib_bytes(&exact, "VmSwap:"),
            Some(boundary_kib * 1024)
        );
        assert_eq!(
            parse_proc_status_kib_bytes(&format!("VmSwap: {} kB\n", boundary_kib + 1), "VmSwap:"),
            None
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_process_vm_swap_and_locked_bytes_are_readable() {
        assert!(process_vm_swap_bytes().is_some());
        assert!(process_vm_locked_bytes().is_some());
    }

    #[test]
    fn missing_clock_and_page_size_only_hide_dependent_metrics() {
        let fixture = Fixture::new();
        fixture.write_process_stat();
        fixture.write_descriptors(&["0", "1"]);
        let no_ticks = read_procfs(&fixture.root, 0, 4096);
        assert_eq!(no_ticks.cpu_seconds, None);
        assert_eq!(no_ticks.resident_memory_bytes, Some(28_672));
        let no_pages = read_procfs(&fixture.root, 100, 0);
        assert_eq!(no_pages.cpu_seconds, Some(3.0));
        assert_eq!(no_pages.resident_memory_bytes, None);
        assert_eq!(no_pages.open_fds, Some(1));
    }
}
