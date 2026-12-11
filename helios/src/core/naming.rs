/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Readable cache-entry names: `<platform>-tp<N>-<UTC timestamp>`.
//!
//! Names are display metadata only. Payload and core identities remain
//! content hashes and signatures; renaming an entry never changes them.

use std::time::{SystemTime, UNIX_EPOCH};

/// Platforms a core may be named for. These are the NVIDIA device
/// identifiers Flare uses for revisions, not SM architecture names.
pub const PLATFORMS: [&str; 20] = [
    "ad102", "ga100", "ga102", "ga103", "ga104", "ga106", "ga107", "ga10b", "gb10", "gb100", "gb102",
    "gb10b", "gb112", "gb120", "gb202", "gb203", "gb205", "gb206", "gb207", "gb300",
];

/// AD102 device identifiers for the SM89 platform: GeForce RTX 4090, 4090 D,
/// RTX 6000/5000/5880 Ada, L40, L40S, and L20.
pub const AD102_DEVICES: [u32; 8] = [
    0x2684, 0x2685, 0x26b1, 0x26b2, 0x26b3, 0x26b5, 0x26b9, 0x26ba,
];

/// GA100 device identifiers for the SM80 platform: A100, A800, A30, AX800, and CMP 170HX.
pub const GA100_DEVICES: [u32; 28] = [
    0x2080, 0x2081, 0x2082, 0x20b0, 0x20b1, 0x20b2, 0x20b3, 0x20b4, 0x20b5, 0x20b6, 0x20b7,
    0x20b8, 0x20b9, 0x20bb, 0x20bd, 0x20be, 0x20bf, 0x20c0, 0x20c2, 0x20f0, 0x20f1, 0x20f2,
    0x20f3, 0x20f5, 0x20f6, 0x20fd, 0x20fe, 0x20ff,
];

/// GA102 device identifiers for the SM86 platform: GeForce RTX 3090 Ti/3090/3080 Ti/3080/3070 Ti,
/// RTX A6000/A5500/A5000/A4500, A40, A10/A10G/A10M, and CMP 90HX.
pub const GA102_DEVICES: [u32; 21] = [
    0x2200, 0x2203, 0x2204, 0x2205, 0x2206, 0x2207, 0x2208, 0x220a, 0x220d, 0x2216, 0x222b,
    0x222f, 0x2230, 0x2231, 0x2232, 0x2233, 0x2235, 0x2236, 0x2237, 0x2238, 0x223f,
];

/// GA103 device identifiers for the SM86 platform: GeForce RTX 3060 Ti (GA103), RTX 3080 Ti
/// Mobile/Laptop, and RTX A5500 Laptop.
pub const GA103_DEVICES: [u32; 4] = [0x2414, 0x2420, 0x2438, 0x2460];

/// GA104 device identifiers for the SM86 platform: GeForce RTX 3070 Ti/3070/3060 Ti/3060,
/// RTX 3080/3070 Mobile, RTX A4000/A4500/A5000 Mobile/A3000 Mobile, and CMP 70HX.
pub const GA104_DEVICES: [u32; 38] = [
    0x2480, 0x2482, 0x2483, 0x2484, 0x2486, 0x2487, 0x2488, 0x2489, 0x248a, 0x248c, 0x248d,
    0x248e, 0x249c, 0x249d, 0x249f, 0x24a0, 0x24a4, 0x24ac, 0x24ad, 0x24af, 0x24b0, 0x24b1,
    0x24b6, 0x24b7, 0x24b8, 0x24b9, 0x24ba, 0x24bb, 0x24bf, 0x24c0, 0x24c7, 0x24c8, 0x24c9,
    0x24dc, 0x24dd, 0x24df, 0x24e0, 0x24fa,
];

/// GA106 device identifiers for the SM86 platform: GeForce RTX 3060/3050, mobile variants, and
/// RTX A2000.
pub const GA106_DEVICES: [u32; 17] = [
    0x2501, 0x2503, 0x2504, 0x2505, 0x2507, 0x2508, 0x2509, 0x2520, 0x2521, 0x2523, 0x252f,
    0x2531, 0x2544, 0x2560, 0x2561, 0x2563, 0x2571,
];

/// GA107 device identifiers for the SM86 platform: GeForce RTX 3050/2050, MX570, RTX A1000/A400/
/// A500/A2000 Mobile, and A2/A16.
pub const GA107_DEVICES: [u32; 34] = [
    0x2582, 0x2583, 0x2584, 0x25a0, 0x25a2, 0x25a3, 0x25a4, 0x25a5, 0x25a6, 0x25a7, 0x25a9,
    0x25aa, 0x25ab, 0x25ac, 0x25ad, 0x25af, 0x25b0, 0x25b2, 0x25b5, 0x25b6, 0x25b8, 0x25b9,
    0x25ba, 0x25bb, 0x25bc, 0x25bd, 0x25e0, 0x25e2, 0x25e5, 0x25ec, 0x25ed, 0x25f9, 0x25fa,
    0x25fb,
];

/// GB10 and RTX Spark N1X (GB20B) device identifiers for the SM121 platform.
pub const GB10_DEVICES: [u32; 6] = [0x2e02, 0x2e03, 0x2e06, 0x2e12, 0x2e13, 0x2e2a];

/// GB100 device identifiers for the SM100 platform: B200, HGX B200, HGX GB200, and B100.
pub const GB100_DEVICES: [u32; 11] = [
    0x2900, 0x2901, 0x2909, 0x290a, 0x2920, 0x2924, 0x2925, 0x293d, 0x2940, 0x2941, 0x297e,
];

/// GB102 device identifiers for the SM100 platform: B100 and DRIVE P2021 variants.
pub const GB102_DEVICES: [u32; 5] = [0x2980, 0x29bb, 0x29bc, 0x29c0, 0x29f1];

/// GB10B device identifiers for the SM110 platform: Jetson AGX Thor and Tegra RP iGPU.
pub const GB10B_DEVICES: [u32; 2] = [0x2b00, 0x3400];

/// GB112 device identifiers for Blackwell data-center derivatives.
pub const GB112_DEVICES: [u32; 3] = [0x3200, 0x3224, 0x323e];

/// GB120 device identifiers for Blackwell data-center derivatives.
pub const GB120_DEVICES: [u32; 1] = [0x3340];

/// GB202 device identifiers for the SM120 platform: GeForce RTX 5090/5090 D and RTX PRO
/// 6000/6000D/5500/5000 Blackwell.
pub const GB202_DEVICES: [u32; 11] = [
    0x2b85, 0x2b87, 0x2b8c, 0x2bb1, 0x2bb2, 0x2bb3, 0x2bb4, 0x2bb5, 0x2bb9, 0x2bbc, 0x2bbd,
];

/// GB203 device identifiers for the SM120 platform: GeForce RTX 5080/5070 Ti/5070, RTX 5090/5080
/// Mobile, and RTX PRO 4500/4000/5000 Mobile/Embedded Blackwell.
pub const GB203_DEVICES: [u32; 15] = [
    0x2c02, 0x2c05, 0x2c09, 0x2c18, 0x2c19, 0x2c31, 0x2c33, 0x2c34, 0x2c38, 0x2c39, 0x2c3a,
    0x2c58, 0x2c59, 0x2c77, 0x2c79,
];

/// GB205 device identifiers for the SM120 platform: GeForce RTX 5070 SUPER/5070/5060, RTX 5070 Ti
/// Mobile, and RTX PRO 3000 Laptop Blackwell.
pub const GB205_DEVICES: [u32; 6] = [0x2f02, 0x2f04, 0x2f06, 0x2f18, 0x2f38, 0x2f58];

/// GB206 device identifiers for the SM120 platform: GeForce RTX 5060 Ti/5060, RTX 5070/5060
/// Mobile, and RTX PRO 2000 Blackwell.
pub const GB206_DEVICES: [u32; 9] = [
    0x2d04, 0x2d05, 0x2d18, 0x2d19, 0x2d30, 0x2d39, 0x2d58, 0x2d59, 0x2d79,
];

/// GB207 device identifiers for the SM120 platform: GeForce RTX 5050, mobile variants, and
/// RTX PRO 1000/500 Blackwell.
pub const GB207_DEVICES: [u32; 6] = [0x2d83, 0x2d98, 0x2db8, 0x2db9, 0x2dd8, 0x2df9];

/// GB110 (GB300/B300) device identifiers for the SM103 platform. `0x31c3` is the SM103 GPU of
/// DGX Station GB300.
pub const GB300_DEVICES: [u32; 9] = [
    0x3180, 0x3182, 0x3183, 0x3184, 0x31a1, 0x31c0, 0x31c2, 0x31c3, 0x31fe,
];

const PCI_PLATFORMS: &[(&str, &[u32])] = &[
    ("ad102", &AD102_DEVICES),
    ("ga100", &GA100_DEVICES),
    ("ga102", &GA102_DEVICES),
    ("ga103", &GA103_DEVICES),
    ("ga104", &GA104_DEVICES),
    ("ga106", &GA106_DEVICES),
    ("ga107", &GA107_DEVICES),
    ("gb10", &GB10_DEVICES),
    ("gb100", &GB100_DEVICES),
    ("gb102", &GB102_DEVICES),
    ("gb10b", &GB10B_DEVICES),
    ("gb112", &GB112_DEVICES),
    ("gb120", &GB120_DEVICES),
    ("gb202", &GB202_DEVICES),
    ("gb203", &GB203_DEVICES),
    ("gb205", &GB205_DEVICES),
    ("gb206", &GB206_DEVICES),
    ("gb207", &GB207_DEVICES),
    ("gb300", &GB300_DEVICES),
];

/// Platform for one NVIDIA PCI id in NVML's `device<<16 | vendor` layout.
///
/// These tables are the single source consumed by Flare's device detection, by
/// core export naming, and by the Orbit agent's reported revision; do not
/// duplicate the identifiers elsewhere.
pub fn platform_from_pci(pci_id: u32) -> Option<&'static str> {
    if pci_id & 0xffff != 0x10de {
        return None;
    }
    let device = pci_id >> 16;
    PCI_PLATFORMS
        .iter()
        .find_map(|(platform, devices)| devices.contains(&device).then_some(*platform))
}

/// Platform for integrated Tegra GPUs that have no PCI device ID in NVML.
///
/// Compute capability 8.7 uniquely identifies NVIDIA Orin (GA10B), and 11.0
/// uniquely identifies NVIDIA Thor (GB10B).
pub fn platform_from_capability(major: u32, minor: u32) -> Option<&'static str> {
    match (major, minor) {
        (8, 7) => Some("ga10b"),
        (11, 0) => Some("gb10b"),
        _ => None,
    }
}

/// UTC `YYYYMMDDHHMM` for one instant, without external crates.
pub fn utc_timestamp(at: SystemTime) -> String {
    let seconds = at
        .duration_since(UNIX_EPOCH)
        .map(|value| value.as_secs())
        .unwrap_or(0);
    let days = (seconds / 86_400) as i64;
    let minutes = (seconds % 86_400) / 60;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}{month:02}{day:02}{:02}{:02}",
        minutes / 60,
        minutes % 60
    )
}

/// Base entry name for one exported deployment.
pub fn candidate(platform: &str, tensor_parallel: u32, at: SystemTime) -> Option<String> {
    if !PLATFORMS.contains(&platform) || tensor_parallel == 0 {
        return None;
    }
    Some(format!(
        "{platform}-tp{tensor_parallel}-{}",
        utc_timestamp(at)
    ))
}

/// Compatibility label for cores that lack an authenticated device identity.
///
/// This does not widen [`candidate`]'s supported-device mapping. It keeps older
/// cores with only SM or custom deployment identifiers loadable without
/// guessing a device from architecture or the local host.
pub fn unknown_device_candidate(sizes: &[u32], at: SystemTime) -> Option<String> {
    if sizes.is_empty() || sizes.iter().any(|size| *size == 0) {
        return None;
    }
    let label = sizes
        .iter()
        .map(|size| format!("tp{size}"))
        .collect::<Vec<_>>()
        .join("+");
    Some(format!("unknown-device-{label}-{}", utc_timestamp(at)))
}

/// Base entry name for one core's authenticated deployment sizes.
///
/// Sizes are sorted and deduplicated. An unsupported or absent device identity
/// uses the explicit `unknown-device` label; architecture and the local host
/// never supply one.
pub fn deployment_candidate(
    platform: Option<&str>,
    sizes: &[u32],
    at: SystemTime,
) -> Option<String> {
    let mut sizes = sizes.to_vec();
    sizes.sort_unstable();
    sizes.dedup();
    if sizes.is_empty() || sizes.iter().any(|size| *size == 0) {
        return None;
    }
    let Some(platform) = platform.filter(|platform| PLATFORMS.contains(platform)) else {
        return unknown_device_candidate(&sizes, at);
    };
    if let [size] = sizes.as_slice() {
        return candidate(platform, *size, at);
    }
    let label = sizes
        .iter()
        .map(|size| format!("tp{size}"))
        .collect::<Vec<_>>()
        .join("+");
    Some(format!("{platform}-{label}-{}", utc_timestamp(at)))
}

/// Same-minute collision label: the second attempt is `-2`, then `-3`, and so on.
pub fn collision(base: &str, ordinal: u32) -> Option<String> {
    (ordinal >= 2).then(|| format!("{base}-{ordinal}"))
}

/// Parsed components of a timestamped cache entry name.
///
/// Matches names produced by [`candidate`], [`deployment_candidate`],
/// [`unknown_device_candidate`], and [`collision`]:
/// `<platform>-tp<N>[+tp<M>...]-<YYYYMMDDHHMM>[-<ordinal>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedVersion<'a> {
    /// Platform and tensor-parallel build label (for example `gb202-tp1`,
    /// `gb202-tp1+tp2`, or `unknown-device-tp1`).
    pub build: &'a str,
    /// UTC minute-resolution timestamp (`YYYYMMDDHHMM`).
    pub timestamp: &'a str,
    /// Collision ordinal within the same minute: `1` for bare timestamps,
    /// `2` and above for `-2`, `-3`, ... suffixes.
    pub ordinal: u32,
}

impl<'a> ParsedVersion<'a> {
    /// Comparable chronological key within one build.
    pub fn order(&self) -> (&'a str, u32) {
        (self.timestamp, self.ordinal)
    }
}

/// Parse a timestamped cache entry name into its build label and chronological order.
///
/// Custom or unrecognized names return `None`.
pub fn parse_version(version: &str) -> Option<ParsedVersion<'_>> {
    let (prefix, tail) = version.rsplit_once('-')?;
    let (build, timestamp, ordinal) = if tail.len() == 12 {
        (prefix, tail, 1)
    } else {
        if tail.is_empty()
            || tail.starts_with('0')
            || !tail.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let ordinal = tail.parse::<u32>().ok().filter(|ordinal| *ordinal >= 2)?;
        let (build, timestamp) = prefix.rsplit_once('-')?;
        (build, timestamp, ordinal)
    };
    if timestamp.len() != 12 || !timestamp.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if !is_valid_build(build) {
        return None;
    }
    Some(ParsedVersion {
        build,
        timestamp,
        ordinal,
    })
}

fn is_valid_build(build: &str) -> bool {
    let Some((platform, deployments)) = build.rsplit_once('-') else {
        return false;
    };
    if platform.is_empty() || deployments.is_empty() {
        return false;
    }
    deployments.split('+').all(|segment| {
        let Some(size) = segment.strip_prefix("tp") else {
            return false;
        };
        !size.is_empty()
            && !size.starts_with('0')
            && size.bytes().all(|byte| byte.is_ascii_digit())
            && size.parse::<u32>().is_ok_and(|value| value > 0)
    })
}

/// Howard Hinnant's civil-from-days algorithm, for UTC fields only.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn at(seconds: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(seconds)
    }

    #[test]
    fn timestamps_are_utc_and_minute_resolved() {
        assert_eq!(utc_timestamp(UNIX_EPOCH), "197001010000");
        // 2026-10-17T09:23:00Z
        assert_eq!(utc_timestamp(at(1_792_228_980)), "202610170923");
        // Leap day.
        assert_eq!(utc_timestamp(at(1_709_164_800)), "202402290000");
        // One minute later, same day.
        assert_eq!(utc_timestamp(at(1_792_229_040)), "202610170924");
    }

    #[test]
    fn deployments_name_by_platform_and_tensor_parallel() {
        assert_eq!(
            candidate("gb202", 1, at(1_792_228_980)).as_deref(),
            Some("gb202-tp1-202610170923")
        );
        assert_eq!(
            candidate("gb10", 8, at(1_792_228_980)).as_deref(),
            Some("gb10-tp8-202610170923")
        );
        assert!(candidate("sm120", 1, at(0)).is_none());
        assert!(candidate("gb202", 0, at(0)).is_none());
    }

    #[test]
    fn pci_ids_select_the_platform_identifier() {
        let mut seen = std::collections::HashSet::new();
        for &(platform, devices) in PCI_PLATFORMS {
            assert!(PLATFORMS.contains(&platform), "missing {platform}");
            for &device in devices {
                assert!(
                    seen.insert(device),
                    "duplicate PCI device {device:#06x} in {platform}"
                );
                assert_eq!(
                    platform_from_pci(device << 16 | 0x10de),
                    Some(platform),
                    "{platform} {device:#06x}"
                );
                assert_eq!(
                    platform_from_pci(device << 16 | 0x1af4),
                    None,
                    "non-NVIDIA vendor {device:#06x}"
                );
            }
        }
        // Representative literals across Ampere and Blackwell dies.
        assert_eq!(platform_from_pci(0x20b2_10de), Some("ga100"));
        assert_eq!(platform_from_pci(0x2204_10de), Some("ga102"));
        assert_eq!(platform_from_pci(0x2230_10de), Some("ga102"));
        assert_eq!(platform_from_pci(0x2414_10de), Some("ga103"));
        assert_eq!(platform_from_pci(0x2484_10de), Some("ga104"));
        assert_eq!(platform_from_pci(0x2503_10de), Some("ga106"));
        assert_eq!(platform_from_pci(0x2582_10de), Some("ga107"));
        assert_eq!(platform_from_pci(0x2e12_10de), Some("gb10"));
        assert_eq!(platform_from_pci(0x2e13_10de), Some("gb10"));
        assert_eq!(platform_from_pci(0x2901_10de), Some("gb100"));
        assert_eq!(platform_from_pci(0x29bc_10de), Some("gb102"));
        assert_eq!(platform_from_pci(0x2b00_10de), Some("gb10b"));
        assert_eq!(platform_from_pci(0x3200_10de), Some("gb112"));
        assert_eq!(platform_from_pci(0x3340_10de), Some("gb120"));
        assert_eq!(platform_from_pci(0x2b85_10de), Some("gb202"));
        assert_eq!(platform_from_pci(0x2bbc_10de), Some("gb202"));
        assert_eq!(platform_from_pci(0x2bbd_10de), Some("gb202"));
        assert_eq!(platform_from_pci(0x2c31_10de), Some("gb203"));
        assert_eq!(platform_from_pci(0x2c02_10de), Some("gb203"));
        assert_eq!(platform_from_pci(0x2f04_10de), Some("gb205"));
        assert_eq!(platform_from_pci(0x2d04_10de), Some("gb206"));
        assert_eq!(platform_from_pci(0x2d83_10de), Some("gb207"));
        assert_eq!(platform_from_pci(0x3182_10de), Some("gb300"));
        assert_eq!(platform_from_pci(0x31c2_10de), Some("gb300"));
        assert_eq!(platform_from_pci(0x31c3_10de), Some("gb300"));
        // AD102 (SM89) devices map to ad102; unlisted, Turing, and Hopper IDs stay None.
        assert_eq!(platform_from_pci(0x2684_10de), Some("ad102"));
        assert_eq!(platform_from_pci(0x2685_10de), Some("ad102"));
        assert_eq!(platform_from_pci(0x26b1_10de), Some("ad102"));
        assert_eq!(platform_from_pci(0x26ba_10de), Some("ad102"));
        assert_eq!(platform_from_pci(0x2e07_10de), None);
        assert_eq!(platform_from_pci(0x1e02_10de), None);
        assert_eq!(platform_from_pci(0x2330_10de), None);
        // Integrated Tegra GPUs without PCI device IDs.
        assert_eq!(platform_from_capability(8, 7), Some("ga10b"));
        assert_eq!(platform_from_capability(11, 0), Some("gb10b"));
        assert_eq!(platform_from_capability(12, 1), None);
        assert_eq!(platform_from_capability(8, 6), None);
    }

    #[test]
    fn unknown_device_labels_are_explicit_and_never_use_sm_names() {
        let base = unknown_device_candidate(&[1], at(1_792_228_980)).unwrap();
        assert_eq!(base, "unknown-device-tp1-202610170923");
        assert!(!base.contains("sm120"));
        let union = unknown_device_candidate(&[1, 2], at(1_792_228_980)).unwrap();
        assert_eq!(union, "unknown-device-tp1+tp2-202610170923");
        assert!(unknown_device_candidate(&[], at(0)).is_none());
        assert!(unknown_device_candidate(&[0], at(0)).is_none());
    }

    #[test]
    fn deployments_name_by_signed_platform_and_sorted_union_sizes() {
        let at = at(1_792_228_980);
        assert_eq!(
            deployment_candidate(Some("gb202"), &[2, 1], at).as_deref(),
            Some("gb202-tp1+tp2-202610170923")
        );
        assert_eq!(
            deployment_candidate(Some("sm120"), &[1], at).as_deref(),
            Some("unknown-device-tp1-202610170923")
        );
        assert_eq!(
            deployment_candidate(None, &[2, 1], at).as_deref(),
            Some("unknown-device-tp1+tp2-202610170923")
        );
        assert!(deployment_candidate(None, &[], at).is_none());
        assert!(deployment_candidate(Some("gb202"), &[0], at).is_none());
    }

    #[test]
    fn same_minute_collisions_get_numeric_suffixes() {
        let base = candidate("gb202", 1, at(1_792_228_980)).unwrap();
        assert!(collision(&base, 1).is_none());
        assert_eq!(collision(&base, 2).unwrap(), format!("{base}-2"));
        assert_eq!(collision(&base, 3).unwrap(), format!("{base}-3"));
    }

    #[test]
    fn parse_version_recovers_build_timestamp_and_numeric_collision_order() {
        let first = parse_version("gb10-tp1-202611282212").unwrap();
        let second = parse_version("gb10-tp1-202611282212-2").unwrap();
        let tenth = parse_version("gb10-tp1-202611282212-10").unwrap();
        let next_minute = parse_version("gb10-tp1-202611282213").unwrap();
        assert_eq!(
            first,
            ParsedVersion {
                build: "gb10-tp1",
                timestamp: "202611282212",
                ordinal: 1,
            }
        );
        assert_eq!(second.build, "gb10-tp1");
        assert_eq!(tenth.build, "gb10-tp1");
        assert!(first.order() < second.order());
        assert!(second.order() < tenth.order());
        assert!(tenth.order() < next_minute.order());

        let union = parse_version("gb202-tp1+tp2-202610170923-3").unwrap();
        assert_eq!(
            union,
            ParsedVersion {
                build: "gb202-tp1+tp2",
                timestamp: "202610170923",
                ordinal: 3,
            }
        );
        let unknown = parse_version("unknown-device-tp1+tp4-202610170923").unwrap();
        assert_eq!(unknown.build, "unknown-device-tp1+tp4");
        assert_eq!(unknown.ordinal, 1);

        for invalid in [
            "custom-core",
            "version-one",
            "gb10-tp1-build",
            "gb10-tp0-202611282212",
            "gb10-tp01-202611282212",
            "gb10-tp1+-202611282212",
            "-tp1-202611282212",
            "my-tp-experiment-202611282212",
            "gb10-tp1-202611282212-1",
            "gb10-tp1-202611282212-02",
            "gb10-tp1-202611282212-+2",
            "gb10-tp1-20261128221",
            "gb10-tp1-2026112822123",
            "abcdef0123456789-legacy",
        ] {
            assert!(
                parse_version(invalid).is_none(),
                "unexpectedly parsed {invalid:?}"
            );
        }
    }
}
