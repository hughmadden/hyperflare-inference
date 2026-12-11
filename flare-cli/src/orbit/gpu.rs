/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GPU inventory read through the shared NVML loader (`flare_helios::nvml`). NVML queries the
//! driver without creating a CUDA context, so the agent can report every GPU on its host,
//! including GPUs that running ranks own.

use std::ffi::c_int;

use flare_helios::nvml::{CLOCK_SM, NOT_SUPPORTED, Nvml, TEMPERATURE_GPU};
use flare_helios::runtime_core::MemorySnapshot;
use serde::{Deserialize, Serialize};

use super::Failure;

/// One GPU as the agent reports it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gpu {
    /// NVML enumeration index. It need not equal the CUDA device ordinal; select devices by
    /// [`Gpu::uuid`].
    pub index: u32,
    /// `GPU-xxxxxxxx-...` as NVML reports it, a form `CUDA_VISIBLE_DEVICES` accepts.
    pub uuid: String,
    /// Product name, such as `NVIDIA GB300`.
    pub name: String,
    /// Flare hardware revision: a `PLATFORMS` name, or `sm{major}{minor}` for an unlisted
    /// compute capability.
    pub revision: String,
    /// Device memory in bytes. NVML reports no device memory for an integrated GPU that shares
    /// host memory (GB10); this field then holds the host's total memory.
    pub memory_total: u64,
    /// Unallocated device memory in bytes, or the host's available memory for an integrated GPU.
    pub memory_free: u64,
    /// True when the GPU shares host DRAM (integrated unified-memory SoC such as GB10/Orin).
    #[serde(default)]
    pub integrated: bool,
    /// Percent of the sample period in which a kernel ran; absent when NVML does not report it.
    #[serde(default)]
    pub utilization: Option<u32>,
    /// Percent of the sample period in which the memory controller was busy, the share of the
    /// GPU's peak memory bandwidth in use; absent when NVML does not report it.
    #[serde(default)]
    pub memory_utilization: Option<u32>,
    /// GPU temperature in degrees Celsius; absent when NVML does not report it.
    #[serde(default)]
    pub temperature: Option<u32>,
    /// SM clock in MHz; absent when NVML does not report it.
    #[serde(default)]
    pub clock_mhz: Option<u32>,
}

/// Every GPU NVML reports, in NVML index order. Fails with an error naming `libnvidia-ml.so.1`
/// when that library cannot be loaded.
pub fn enumerate() -> Result<Vec<Gpu>, Failure> {
    let nvml = Nvml::load().map_err(Failure::from)?;
    let count = nvml
        .device_count()
        .map_err(|code| check(nvml, "nvmlDeviceGetCount_v2", code))?;
    let mut gpus = Vec::with_capacity(count as usize);
    for index in 0..count {
        let device = nvml
            .device_by_index(index)
            .map_err(|code| check(nvml, "nvmlDeviceGetHandleByIndex_v2", code))?;
        let uuid = nvml
            .device_uuid(device)
            .map_err(|code| check(nvml, "nvmlDeviceGetUUID", code))?;
        let name = nvml
            .device_name(device)
            .map_err(|code| check(nvml, "nvmlDeviceGetName", code))?;
        let pci_device_id = match nvml.device_pci_info(device) {
            Ok(pci) => pci.device_id,
            Err(NOT_SUPPORTED) => 0,
            Err(code) => return Err(check(nvml, "nvmlDeviceGetPciInfo_v3", code)),
        };
        let (major, minor) = nvml
            .device_cuda_compute_capability(device)
            .ok_or_else(|| Failure::from("NVML missing nvmlDeviceGetCudaComputeCapability"))?
            .map_err(|code| check(nvml, "nvmlDeviceGetCudaComputeCapability", code))?;
        let (memory_total, memory_free, integrated) = match nvml.device_memory_info(device) {
            Ok(memory) if memory.total > 0 && memory.total != u64::MAX => {
                (memory.total, memory.free.min(memory.total), false)
            }
            Ok(_) | Err(NOT_SUPPORTED) => {
                let host = host_memory()?;
                (host.total, host.free, true)
            }
            Err(code) => return Err(check(nvml, "nvmlDeviceGetMemoryInfo", code)),
        };

        // Readings a GPU does not support are absent rather than failing the inventory.
        let (utilization, memory_utilization) = match nvml.device_utilization_rates(device) {
            Ok(rates) => (Some(rates.gpu), Some(rates.memory)),
            Err(NOT_SUPPORTED) => (None, None),
            Err(code) => return Err(check(nvml, "nvml reading", code)),
        };
        let temperature = match nvml.device_temperature(device, TEMPERATURE_GPU) {
            Ok(value) => Some(value),
            Err(NOT_SUPPORTED) => None,
            Err(code) => return Err(check(nvml, "nvml reading", code)),
        };
        let clock_mhz = match nvml.device_clock_info(device, CLOCK_SM) {
            Ok(value) => Some(value),
            Err(NOT_SUPPORTED) => None,
            Err(code) => return Err(check(nvml, "nvml reading", code)),
        };

        gpus.push(Gpu {
            index,
            uuid,
            name,
            revision: revision(pci_device_id, major, minor),
            memory_total,
            memory_free,
            integrated,
            utilization,
            memory_utilization,
            temperature,
            clock_mhz,
        });
    }
    Ok(gpus)
}

/// The Flare hardware revision of a compute capability, for devices the PCI table does not list
/// and cores that record no device identity.
pub fn capability_revision(major: i32, minor: i32) -> String {
    if major > 0
        && minor >= 0
        && let Some(platform) =
            flare_helios::core::naming::platform_from_capability(major as u32, minor as u32)
    {
        return platform.into();
    }
    match (major, minor) {
        (12, 1) => "gb10".into(),
        (12, 0) => "gb202".into(),
        (10, 3) => "gb300".into(),
        _ => format!("sm{major}{minor}"),
    }
}

/// The revision a core requires of its GPUs: the platform recorded in its signed device identity
/// when that is one Flare names, otherwise the capability of the architecture it was prepared for
/// (legacy cores record no device identity).
pub fn core_revision(hardware: &str, major: i32, minor: i32) -> String {
    if flare_helios::core::naming::PLATFORMS.contains(&hardware) {
        return hardware.to_owned();
    }
    capability_revision(major, minor)
}

/// The `CUDA_VISIBLE_DEVICES` value that exposes exactly `uuids`, in that order.
pub fn visible_devices(uuids: &[String]) -> String {
    uuids.join(",")
}

fn check(nvml: &Nvml, call: &str, code: c_int) -> Failure {
    let message = nvml.error_string(code);
    format!("NVML {call} failed with {code} ({message})").into()
}

fn revision(pci_device_id: u32, major: c_int, minor: c_int) -> String {
    flare_helios::core::naming::platform_from_pci(pci_device_id)
        .map(str::to_owned)
        .unwrap_or_else(|| capability_revision(major, minor))
}

/// Known unified-memory SoC revisions used only as a fallback when an older agent omits the
/// explicit `integrated` GPU field in `STATUS`.
pub fn is_integrated_revision(revision: &str) -> bool {
    matches!(revision, "gb10" | "gb10b" | "ga10b")
}

/// Total and available host memory in bytes (cgroup v2 clamped on Linux), which an integrated GPU
/// allocates from and discrete GPUs use for mapped-host weights and async transfer pools.
pub fn host_memory() -> Result<MemorySnapshot, Failure> {
    flare_helios::runtime_core::host_ram_bytes()
        .ok_or_else(|| Failure::from("cannot determine host memory"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_ids_select_the_revision_before_compute_capability() {
        assert_eq!(revision(0x31c210de, 9, 9), "gb300");
        assert_eq!(revision(0x31c310de, 9, 9), "gb300");
        assert_eq!(revision(0x2e1210de, 12, 1), "gb10");
        assert_eq!(revision(0x2e1310de, 12, 1), "gb10");
        assert_eq!(revision(0x2bb410de, 12, 0), "gb202");
        assert_eq!(revision(0x2b8510de, 9, 9), "gb202");
        assert_eq!(revision(0x2c3110de, 12, 0), "gb203");
        assert_eq!(revision(0x290110de, 10, 0), "gb100");
        assert_eq!(revision(0x220410de, 8, 6), "ga102");
        assert_eq!(revision(0x248410de, 8, 6), "ga104");
        assert_eq!(revision(0x268410de, 8, 9), "ad102");
        assert_eq!(revision(0x268510de, 8, 9), "ad102");
        assert_eq!(revision(0x26b110de, 8, 9), "ad102");
    }

    #[test]
    fn unknown_pci_ids_fall_back_to_compute_capability() {
        assert_eq!(revision(0x31c410de, 10, 3), "gb300");
        assert_eq!(revision(0x31c21234, 9, 0), "sm90");
        assert_eq!(revision(0x2e0710de, 12, 1), "gb10");
        assert_eq!(revision(0x2c0010de, 12, 0), "gb202");
        assert_eq!(revision(0x2bb41234, 9, 0), "sm90");
        assert_eq!(revision(0x233010de, 9, 0), "sm90");
        assert_eq!(revision(0x29ff10de, 10, 0), "sm100");
        assert_eq!(revision(0, 8, 7), "ga10b");
        assert_eq!(revision(0, 8, 9), "sm89");
        assert_eq!(revision(0, 11, 0), "gb10b");
        assert_eq!(revision(0x24ff10de, 8, 6), "sm86");
    }

    #[test]
    fn a_core_requires_the_revision_its_device_identity_records() {
        // Compute capability 12.0 covers several dies, so the signed identity decides.
        assert_eq!(core_revision("gb203", 12, 0), "gb203");
        assert_eq!(core_revision("ga104", 8, 6), "ga104");
        assert_eq!(core_revision("ad102", 8, 9), "ad102");
        // A legacy core records no device identity and keeps the capability fallback.
        assert_eq!(core_revision("", 12, 0), "gb202");
        assert_eq!(core_revision("", 8, 9), "sm89");
        assert_eq!(core_revision("", 11, 0), "gb10b");
        assert_eq!(core_revision("sm120", 9, 0), "sm90");
    }

    #[test]
    fn visible_devices_lists_uuids_in_order() {
        let uuids = ["GPU-b".to_string(), "GPU-a".to_string()];
        assert_eq!(visible_devices(&uuids), "GPU-b,GPU-a");
        assert_eq!(visible_devices(&uuids[..1]), "GPU-b");
        assert_eq!(visible_devices(&[]), "");
    }

    #[test]
    fn host_memory_and_integrated_revision_fallback_work() {
        let host = host_memory().unwrap();
        assert!(host.total > 0 && host.free <= host.total, "{host:?}");
        assert!(is_integrated_revision("gb10"));
        assert!(is_integrated_revision("gb10b"));
        assert!(is_integrated_revision("ga10b"));
        assert!(!is_integrated_revision("gb202"));
        assert!(!is_integrated_revision("gb300"));
        assert!(!is_integrated_revision("ad102"));
    }

    #[test]
    fn enumeration_reports_uuids_and_memory_when_nvml_is_present() {
        // Hosts without the NVIDIA driver have nothing to enumerate.
        let Ok(gpus) = enumerate() else { return };
        for (position, gpu) in gpus.iter().enumerate() {
            assert_eq!(gpu.index as usize, position);
            assert!(gpu.uuid.starts_with("GPU-"), "{gpu:?}");
            assert!(!gpu.name.is_empty(), "{gpu:?}");
            assert!(gpu.memory_total > 0, "{gpu:?}");
            assert!(gpu.memory_free <= gpu.memory_total, "{gpu:?}");
        }
    }
}
