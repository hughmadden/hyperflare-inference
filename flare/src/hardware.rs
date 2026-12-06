/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hardware revision selection through NVML without initializing CUDA.

#[path = "hardware_monitor.rs"]
mod monitor;
pub use monitor::{HardwareMonitor, HardwareSnapshot};

use std::ffi::{CString, c_int};

use flare_helios::nvml::{NOT_SUPPORTED as NVML_ERROR_NOT_SUPPORTED, Nvml};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn platform(pci_id: u32) -> Option<&'static str> {
    // Single mapping table shared with core export naming.
    flare_helios::core::naming::platform_from_pci(pci_id)
}

fn platform_from_capability(major: u32, minor: u32) -> Option<&'static str> {
    flare_helios::core::naming::platform_from_capability(major, minor)
}

pub fn detect(count: usize) -> Result<&'static str> {
    let indices: Vec<_> = (0..count as i32).collect();
    detect_devices(&indices)
}

pub fn detect_devices(indices: &[i32]) -> Result<&'static str> {
    let inherited = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let visible = crate::environment::visibility(indices, inherited.as_deref())?;
    let nvml = Nvml::load().map_err(|error| {
        format!("cannot detect hardware without NVIDIA NVML: {error}; specify --revision")
    })?;
    let mut selected = None;
    for entry in visible.split(',') {
        let device = if let Ok(index) = entry.parse::<u32>() {
            nvml.device_by_index(index)
                .map_err(|code| nvml_error("nvmlDeviceGetHandleByIndex_v2", code))?
        } else if entry.len() == 40 {
            let uuid = CString::new(entry)?;
            nvml.device_by_uuid(&uuid)
                .map_err(|code| nvml_error("nvmlDeviceGetHandleByUUID", code))?
        } else {
            let total = nvml
                .device_count()
                .map_err(|code| nvml_error("nvmlDeviceGetCount_v2", code))?;
            let mut candidates = Vec::new();
            for index in 0..total {
                let candidate = nvml
                    .device_by_index(index)
                    .map_err(|code| nvml_error("nvmlDeviceGetHandleByIndex_v2", code))?;
                let uuid = nvml
                    .device_uuid(candidate)
                    .map_err(|code| nvml_error("nvmlDeviceGetUUID", code))?;
                candidates.push((uuid, candidate));
            }
            candidates[unique_uuid(entry, &candidates)?].1
        };
        let detected = match nvml.device_pci_info(device) {
            Err(NVML_ERROR_NOT_SUPPORTED) => {
                let capability = nvml
                    .device_cuda_compute_capability(device)
                    .and_then(|res| res.ok())
                    .and_then(|(major, minor)| {
                        (major > 0 && minor >= 0).then_some((major as u32, minor as u32))
                    });
                capability
                    .and_then(|(major, minor)| platform_from_capability(major, minor))
                    .ok_or_else(|| {
                        format!(
                            "GPU {entry} does not report a PCI ID and has unsupported compute capability; specify --revision"
                        )
                    })?
            }
            Err(code) => return Err(nvml_error("nvmlDeviceGetPciInfo_v3", code)),
            Ok(pci) => platform(pci.device_id).ok_or_else(|| {
                format!(
                    "GPU {entry} has unsupported PCI ID {:#010x}; specify --revision",
                    pci.device_id
                )
            })?,
        };
        if selected.is_some_and(|value| value != detected) {
            return Err(
                "selected GPUs span multiple platforms; select one platform or specify --revision"
                    .into(),
            );
        }
        selected = Some(detected);
    }
    selected.ok_or_else(|| "select at least one GPU or specify --revision".into())
}

/// Driver-reported GPU metadata; querying NVML creates no CUDA context.
#[derive(Clone, Debug, Default)]
pub struct GpuInfo {
    pub ordinal: u32,
    pub visible_ordinal: Option<u32>,
    pub name: String,
    pub uuid: String,
    pub total_memory_bytes: Option<u64>,
    pub free_memory_bytes: Option<u64>,
    pub architecture: Option<[u32; 2]>,
    pub platform: Option<String>,
}

/// Enumerate actual NVIDIA devices and their inherited visibility without changing process policy.
pub fn inventory() -> Result<Vec<GpuInfo>> {
    let nvml =
        Nvml::load().map_err(|error| format!("NVIDIA device information is unavailable: {error}"))?;
    let count = nvml
        .device_count()
        .map_err(|code| format!("NVIDIA device enumeration failed with NVML error {code}"))?;
    let mut devices = Vec::new();
    for ordinal in 0..count {
        let device = nvml
            .device_by_index(ordinal)
            .map_err(|code| format!("Cannot query NVIDIA GPU {ordinal}: NVML error {code}"))?;
        let name = nvml
            .device_name(device)
            .unwrap_or_else(|_| format!("NVIDIA GPU {ordinal}"));
        let uuid = nvml.device_uuid(device).unwrap_or_default();
        let memory = nvml.device_memory_info(device).ok();
        let memory_known =
            memory.is_some_and(|info| info.total > 0 && info.total != u64::MAX);
        let architecture = nvml
            .device_cuda_compute_capability(device)
            .and_then(|res| res.ok())
            .and_then(|(major, minor)| {
                (major > 0 && minor >= 0).then_some([major as u32, minor as u32])
            });
        let platform = nvml
            .device_pci_info(device)
            .ok()
            .and_then(|pci| platform(pci.device_id))
            .or_else(|| {
                architecture.and_then(|[major, minor]| platform_from_capability(major, minor))
            })
            .map(str::to_owned);
        // NVML also enumerates accelerators without CUDA capability or a supported GPU identity.
        if architecture.is_none() && platform.is_none() {
            continue;
        }
        devices.push(GpuInfo {
            ordinal,
            visible_ordinal: None,
            name,
            uuid,
            total_memory_bytes: memory.filter(|_| memory_known).map(|info| info.total),
            free_memory_bytes: memory
                .filter(|info| memory_known && info.free <= info.total)
                .map(|info| info.free),
            architecture,
            platform,
        });
    }
    assign_visibility(
        &mut devices,
        std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref(),
    )?;
    Ok(devices)
}

fn assign_visibility(devices: &mut [GpuInfo], inherited: Option<&str>) -> Result<()> {
    let Some(inherited) = inherited else {
        for (visible, device) in devices.iter_mut().enumerate() {
            device.visible_ordinal = Some(visible as u32);
        }
        return Ok(());
    };
    let inherited = inherited.trim();
    if inherited.is_empty() || inherited == "-1" {
        return Ok(());
    }
    crate::environment::visibility(&[0], Some(inherited))?;
    for (visible, identifier) in inherited.split(',').map(str::trim).enumerate() {
        let matches = devices
            .iter()
            .enumerate()
            .filter_map(|(index, device)| {
                let matches = identifier.parse::<u32>().map_or_else(
                    |_| !device.uuid.is_empty() && device.uuid.starts_with(identifier),
                    |ordinal| device.ordinal == ordinal,
                );
                matches.then_some(index)
            })
            .collect::<Vec<_>>();
        let [index] = matches.as_slice() else {
            return Err(format!("CUDA_VISIBLE_DEVICES entry {identifier:?} does not identify one detected NVIDIA GPU").into());
        };
        if devices[*index].visible_ordinal.is_some() {
            return Err("CUDA_VISIBLE_DEVICES lists a GPU more than once".into());
        }
        devices[*index].visible_ordinal = Some(visible as u32);
    }
    Ok(())
}

fn unique_uuid<T>(prefix: &str, candidates: &[(String, T)]) -> Result<usize> {
    let mut matches = candidates
        .iter()
        .enumerate()
        .filter(|(_, (uuid, _))| uuid.starts_with(prefix));
    match (matches.next(), matches.next()) {
        (Some((index, _)), None) => Ok(index),
        _ => {
            Err(format!("CUDA_VISIBLE_DEVICES entry {prefix} must identify exactly one GPU").into())
        }
    }
}

fn nvml_error(operation: &str, code: c_int) -> Box<dyn std::error::Error> {
    format!("hardware detection: {operation} failed with NVML error {code}; specify --revision")
        .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_inventory_visibility_preserves_indices_and_requires_unique_uuid_prefixes() {
        let mut devices = vec![
            GpuInfo {
                ordinal: 0,
                uuid: "GPU-aaaa".into(),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                ..Default::default()
            },
        ];
        assign_visibility(&mut devices, Some("1,0")).unwrap();
        assert_eq!(devices[1].visible_ordinal, Some(0));
        assert_eq!(devices[0].visible_ordinal, Some(1));
        for device in &mut devices {
            device.visible_ordinal = None;
        }
        assign_visibility(&mut devices, Some("GPU-bb")).unwrap();
        assert_eq!(devices[1].visible_ordinal, Some(0));
        assert_eq!(devices[0].visible_ordinal, None);
        for device in &mut devices {
            device.visible_ordinal = None;
        }
        assert!(assign_visibility(&mut devices, Some("GPU-")).is_err());
        assign_visibility(&mut devices, Some("")).unwrap();
        assert!(
            devices
                .iter()
                .all(|device| device.visible_ordinal.is_none())
        );
        assign_visibility(&mut devices, Some("-1")).unwrap();
        assert!(
            devices
                .iter()
                .all(|device| device.visible_ordinal.is_none())
        );
    }

    #[test]
    fn gpu_inventory_visibility_matches_nvml_ordinal_when_non_cuda_devices_skipped() {
        let mut devices = vec![
            GpuInfo {
                ordinal: 1,
                uuid: "GPU-bbbb".into(),
                ..Default::default()
            },
            GpuInfo {
                ordinal: 3,
                uuid: "GPU-dddd".into(),
                ..Default::default()
            },
        ];
        assign_visibility(&mut devices, Some("3,1")).unwrap();
        assert_eq!(devices[0].visible_ordinal, Some(1));
        assert_eq!(devices[1].visible_ordinal, Some(0));
        for device in &mut devices {
            device.visible_ordinal = None;
        }
        assert!(assign_visibility(&mut devices, Some("0")).is_err());
    }

    #[test]
    fn uuid_selection_requires_an_unambiguous_prefix() {
        let candidates = vec![
            ("GPU-abcdef01".into(), 0usize),
            ("GPU-abcdef02".into(), 1usize),
            ("GPU-12345678".into(), 2usize),
        ];
        assert_eq!(unique_uuid("GPU-abcdef01", &candidates).unwrap(), 0);
        assert_eq!(unique_uuid("GPU-123", &candidates).unwrap(), 2);
        assert!(unique_uuid("GPU-abcdef0", &candidates).is_err());
        assert!(unique_uuid("GPU-999", &candidates).is_err());
    }

    #[test]
    fn pci_ids_select_the_chip_without_matching_marketing_names() {
        assert_eq!(platform(0x2e1210de), Some("gb10"));
        assert_eq!(platform(0x2e0610de), Some("gb10"));
        assert_eq!(platform(0x2bb410de), Some("gb202"));
        assert_eq!(platform(0x2bb110de), Some("gb202"));
        assert_eq!(platform(0x2bb510de), Some("gb202"));
        assert_eq!(platform(0x2b8510de), Some("gb202"));
        assert_eq!(platform(0x31c210de), Some("gb300"));
        assert_eq!(platform(0x31c310de), Some("gb300"));
        assert_eq!(platform(0x268410de), Some("ad102"));
        assert_eq!(platform(0x268510de), Some("ad102"));
        assert_eq!(platform(0x26b110de), Some("ad102"));
        assert_eq!(platform(0x2bb41234), None);
    }
}
