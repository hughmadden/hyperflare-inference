/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host retention of published prefix checkpoints in registered memory and on disk.
//!
//! A GPU prefix checkpoint owns its tail pages, the complete cache pages since its
//! parent, and one continuation-state row. The host store copies those bytes out
//! at publication and copies them back into free GPU
//! ids when a later request matches a checkpoint the GPU no longer holds. The
//! restored bytes are published as an ordinary GPU checkpoint, so the model
//! worker, the scheduler, and the recipes see no difference between a checkpoint
//! produced by prefill and one restored from the host.
//!
#[cfg(all(test, feature = "runtime-core"))]
mod gpu_tests;
pub mod copy_gate;
#[cfg(feature = "runtime-core")]
pub(crate) mod pool;
mod registrar;
pub mod shard;
pub mod transfer;
#[cfg(test)]
pub(crate) use transfer::GpuRankCodec;

pub use copy_gate::{CopyEngineGate, PeerGraphGuard, PeerGraphLeases};

pub use flare_selene::pool::{PoolOptions, parse_pool_address};
use flare_selene::{CacheGeometry, HostStore};

use crate::Result;

pub use flare_selene::offload::{
    KvCompression, PrefixCacheOffload, Preparation, PrepareInputs, PrepareTimings, Prepared,
    Resolved, Shared, input_memory_bytes, parse_drain_on_shutdown, parse_max_age, parse_size,
};

#[derive(Clone, Debug)]
pub struct Binding {
    inner: flare_selene::offload::Binding,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
}

impl Binding {
    pub(crate) fn new(
        inner: flare_selene::offload::Binding,
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
    ) -> Self {
        Self {
            inner,
            gpu_cubins,
            copy_gate,
        }
    }

    pub(crate) fn copy_gate(&self) -> Option<std::sync::Arc<CopyEngineGate>> {
        self.copy_gate.clone()
    }

    pub fn inputs(&self) -> Option<flare_selene::input::InputStore> {
        self.inner.inputs()
    }

    pub fn rank(&self) -> usize {
        self.inner.rank()
    }

    pub fn shares(&self, other: &Self) -> bool {
        self.inner.shares(&other.inner)
    }

    pub fn sharded(&self) -> bool {
        self.inner.sharded()
    }

    pub fn take(&self) -> Option<(Prepared, Vec<std::sync::Arc<Vec<u8>>>)> {
        self.inner
            .take()
            .map(|prepared| (prepared, self.gpu_cubins.clone()))
    }
}

pub fn prepare_with_inputs(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
) -> Result<Preparation> {
    prepare_with_inputs_budget(options, identity, geometry, contexts, inputs, None)
}

pub fn prepare_with_inputs_budget(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
) -> Result<Preparation> {
    prepare_with_inputs_budget_with_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        |_| {},
    )
}

pub fn prepare_with_inputs_budget_with_progress(
    options: &PrefixCacheOffload,
    identity: [u8; 32],
    geometry: Vec<CacheGeometry>,
    contexts: Vec<(usize, i32)>,
    inputs: PrepareInputs,
    host_budget: Option<u64>,
    on_step: impl FnMut(&str),
) -> Result<Preparation> {
    Ok(flare_selene::offload::prepare_with_inputs_budget_with_progress(
        options,
        identity,
        geometry,
        contexts,
        inputs,
        host_budget,
        &registrar::CudaRegistrar,
        on_step,
    )?)
}

pub fn open(
    prepared: Prepared,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<CopyEngineGate>>,
) -> Result<Box<dyn HostStore>> {
    Ok(flare_selene::offload::open(
        prepared,
        &transfer::Copiers::with_gate(gpu_cubins, copy_gate),
    )?)
}

/// One bounded ordinary-memory window for serialized prepared inputs and disk-read leases.
pub fn input_staging_bytes(
    contract: &crate::model::PreparedContract,
    buffer_bytes: impl Fn(&str) -> Option<u64>,
) -> Result<u64> {
    use crate::model::contract::ValueSource;
    let mut maximum = 0;
    for graph in &contract.graphs {
        let mut bytes = 0u64;
        for binding in graph
            .inputs
            .iter()
            .filter(|binding| binding.source == ValueSource::ImageTensor)
        {
            let input =
                buffer_bytes(&binding.buffer).ok_or("prepared image input buffer is absent")?;
            bytes = bytes
                .checked_add(input)
                .ok_or("prepared image input extent overflows")?;
        }
        maximum = maximum.max(bytes);
    }
    if maximum == 0 {
        Ok(0)
    } else {
        maximum
            .checked_add(4096)
            .ok_or_else(|| "prepared input staging extent overflows".into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupOutcome {
    NoMatch,
    CostRejected,
    CapacityRejected,
    EnqueueRejected,
    Admitted,
}
