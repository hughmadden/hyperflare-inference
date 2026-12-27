/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! PyO3 bindings exposing Helios's native Rust `RoceProxy` and ABI-15
//! layout helpers to `ignition.components.roce`.

use pyo3::exceptions::PyValueError;
#[cfg(target_os = "linux")]
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
#[cfg(target_os = "linux")]
use pyo3::types::PyBytes;

#[cfg(target_os = "linux")]
use std::sync::Mutex;

use helios_core::execution::roce_proxy::{
    ROCE_ABI_VERSION, ROCE_BLOB_BYTES, RoceSeqAbi, roce_layout_for_abi,
};
#[cfg(target_os = "linux")]
use helios_core::execution::roce_proxy::RoceProxy;

/// RoCE proxy ABI version bound to `ignition.components.roce`'s CuTe kernels (`15`).
#[pyfunction]
pub fn roce_abi_version() -> u32 {
    ROCE_ABI_VERSION
}

/// Byte size of one serialized queue-pair connection blob (`2232`).
#[pyfunction]
pub fn roce_blob_bytes() -> usize {
    ROCE_BLOB_BYTES
}

/// Compute the 17-word pinned-region layout offsets for `ignition.components.roce` (ABI 16).
#[pyfunction]
pub fn roce_layout(
    world: usize,
    slot_bytes: u64,
    pipe_bytes: u64,
    varlen_bytes: u64,
) -> PyResult<Vec<u64>> {
    roce_layout_for_abi(RoceSeqAbi::V16U64, world, slot_bytes, pipe_bytes, varlen_bytes)
        .map(|l| l.to_array().to_vec())
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid RoCE region geometry: world={world}, slot_bytes={slot_bytes}, \
                 pipe_bytes={pipe_bytes}, varlen_bytes={varlen_bytes}"
            ))
        })
}

/// Owned native Rust RoCE RDMA proxy handle exposed to `ignition.components.roce`.
#[cfg(target_os = "linux")]
#[pyclass(name = "RoceProxy")]
pub struct PyRoceProxy {
    inner: Mutex<Option<RoceProxy>>,
}

#[cfg(target_os = "linux")]
impl PyRoceProxy {
    fn with_proxy<R>(&self, f: impl FnOnce(&RoceProxy) -> PyResult<R>) -> PyResult<R> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RoceProxy lock poisoned"))?;
        let Some(proxy) = guard.as_ref() else {
            return Err(PyRuntimeError::new_err("RoceProxy is closed"));
        };
        f(proxy)
    }
}

#[cfg(target_os = "linux")]
#[pymethods]
impl PyRoceProxy {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        world: usize,
        rank: usize,
        hca_names: Vec<String>,
        gid_indices: Vec<i32>,
        traffic_class: i32,
        n_lane: usize,
        region_addr: u64,
        region_bytes: u64,
        slot_bytes: u64,
        pipe_bytes: u64,
        varlen_bytes: u64,
    ) -> PyResult<Self> {
        if region_addr == 0 {
            return Err(PyValueError::new_err("RoCE region address is null"));
        }
        let name_refs: Vec<&str> = hca_names.iter().map(|s| s.as_str()).collect();
        // SAFETY: Caller (`ignition.components.roce`) keeps the pinned region alive until `close()`.
        let proxy = unsafe {
            RoceProxy::create_with_gids(
                world,
                rank,
                &name_refs,
                &gid_indices,
                traffic_class,
                n_lane,
                region_addr as *mut u8,
                region_bytes,
                slot_bytes,
                pipe_bytes,
                varlen_bytes,
            )
        }
        .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            inner: Mutex::new(Some(proxy)),
        })
    }

    fn enable_ring(&self) -> PyResult<()> {
        self.with_proxy(|p| p.enable_ring().map_err(PyRuntimeError::new_err))
    }

    fn enable_ring_open(&self) -> PyResult<()> {
        self.with_proxy(|p| p.enable_ring_open().map_err(PyRuntimeError::new_err))
    }

    fn enable_star(&self, hub_rank: usize) -> PyResult<()> {
        self.with_proxy(|p| p.enable_star(hub_rank).map_err(PyRuntimeError::new_err))
    }

    fn local_blob<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let blob = self.with_proxy(|p| p.local_blob().map_err(PyRuntimeError::new_err))?;
        Ok(PyBytes::new(py, &blob))
    }

    fn connect(&self, blobs: &[u8], routes: Vec<i32>, n_rail: usize) -> PyResult<()> {
        self.with_proxy(|p| p.connect(blobs, &routes, n_rail).map_err(PyRuntimeError::new_err))
    }

    fn set_relay(&self, plan: Vec<i32>) -> PyResult<()> {
        self.with_proxy(|p| p.set_relay(&plan).map_err(PyRuntimeError::new_err))
    }

    fn set_hairpin_peers(&self, peers: Vec<u8>) -> PyResult<()> {
        self.with_proxy(|p| p.set_hairpin_peers(&peers).map_err(PyRuntimeError::new_err))
    }

    fn start(&self) -> PyResult<()> {
        self.with_proxy(|p| p.start().map_err(PyRuntimeError::new_err))
    }

    fn stop(&self) -> PyResult<()> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RoceProxy lock poisoned"))?;
        if let Some(proxy) = guard.as_ref() {
            proxy.stop();
        }
        Ok(())
    }

    fn close(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("RoceProxy lock poisoned"))?;
        let _ = guard.take();
        Ok(())
    }

    fn failed(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| p.failed()))
            .unwrap_or(false)
    }

    fn error(&self) -> String {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| p.error()))
            .unwrap_or_default()
    }

    fn stat(&self, which: i32) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| p.stat(which)))
            .unwrap_or(0)
    }

    fn hca_stat(&self, hca: usize, which: i32) -> u64 {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|p| p.hca_stat(hca, which)))
            .unwrap_or(u64::MAX)
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(roce_abi_version, module)?)?;
    module.add_function(wrap_pyfunction!(roce_blob_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(roce_layout, module)?)?;
    #[cfg(target_os = "linux")]
    module.add_class::<PyRoceProxy>()?;
    Ok(())
}
