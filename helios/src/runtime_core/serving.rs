/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::HashSet;

use super::{
    NativeResources, driver::Handle, format::invalid, protobuf::{size, wire},
};
use crate::{
    Result,
    execution::{
        BufferDescriptor, ExecutionManifest, GraphDescriptor, InputBinding, OutputReadback,
        PersistentWorkerDescriptor, TunedBinding, TuningGraphDescriptor,
    },
};

fn build_tuning_graph_descriptors(
    tuning_graphs: &[wire::TuningGraph],
    names: &[String],
    executables: &[Handle],
    completed_early: &HashSet<String>,
) -> Result<Vec<TuningGraphDescriptor>> {
    tuning_graphs
        .iter()
        .map(|graph| {
            if completed_early.contains(&graph.name) {
                if names.contains(&graph.name) {
                    return Err(invalid(
                        "completed early tuning graph must not remain in loaded executables",
                    ));
                }
                return Ok(TuningGraphDescriptor {
                    name: graph.name.clone(),
                    handle: 0,
                    outputs: graph.outputs.clone(),
                    status_buffer: graph.status_buffer.clone(),
                    completed: true,
                });
            }
            let handle = names
                .iter()
                .position(|name| *name == graph.name)
                .and_then(|index| executables.get(index).copied())
                .ok_or_else(|| invalid("tuning metadata references an unknown graph"))?;
            Ok(TuningGraphDescriptor {
                name: graph.name.clone(),
                handle: handle as usize,
                outputs: graph.outputs.clone(),
                status_buffer: graph.status_buffer.clone(),
                completed: false,
            })
        })
        .collect()
}

impl NativeResources {
    pub fn execution_manifest(&self) -> Result<ExecutionManifest> {
        self.execution_manifest_with_cluster(None)
    }

    pub(crate) fn execution_manifest_with_cluster(
        &self,
        cluster: Option<super::ClusterRank>,
    ) -> Result<ExecutionManifest> {
        let execution = self
            .execution
            .as_ref()
            .ok_or_else(|| invalid("core has no serving contract"))?;
        let buffers = execution
            .buffers
            .iter()
            .map(|b| {
                let reference = b
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid("missing execution buffer reference"))?;
                let allocation = self.allocation(&reference.allocation)?;
                let offset = size(reference.offset)?;
                let nbytes = size(b.nbytes)?;
                if offset
                    .checked_add(nbytes)
                    .is_none_or(|end| end > allocation.nbytes)
                {
                    return Err(invalid("execution buffer exceeds its allocation"));
                }
                Ok(BufferDescriptor {
                    name: b.name.clone(),
                    address: allocation.address + offset,
                    nbytes,
                    dtype: b.dtype.as_str().try_into()?,
                    shape: b.shape.iter().copied().map(size).collect::<Result<_>>()?,
                    strides: b.strides.iter().copied().map(size).collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut peer_copy_graphs = Vec::with_capacity(execution.graphs.len());
        let graphs = execution
            .graphs
            .iter()
            .map(|g| {
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == g.name)
                    .ok_or_else(|| invalid("execution references an unknown graph"))?;
                peer_copy_graphs.push(self.graph_uses_copy_gate(index));
                Ok(GraphDescriptor {
                    tuned_bindings: g
                        .tuned_bindings
                        .iter()
                        .map(|binding| TunedBinding {
                            buffer: binding.buffer.clone(),
                            tuning_graph: binding.tuning_graph.clone(),
                        })
                        .collect(),
                    confidence_width: g.confidence_width as usize,
                    draft_tokens: if g.kind == "speculative" {
                        g.draft_tokens.ok_or_else(|| {
                            invalid("speculative graph lacks proposal depth")
                        })? as usize
                    } else {
                        0
                    },
                    packed_token_capacity: size(g.packed_token_capacity)?,
                    name: g.name.clone(),
                    kind: g.kind.as_str().try_into()?,
                    sampling_mode: g.sampling_mode.as_str().try_into()?,
                    handle: self.executables[index] as usize,
                    batch_capacity: size(g.batch_capacity)?,
                    token_capacity: size(g.token_capacity)?,
                    prefill_capacity: size(g.prefill_capacity)?,
                    estimated_duration_ns: g.estimated_duration_ns,
                    output_bindings: g
                        .output_bindings
                        .iter()
                        .map(|binding| OutputReadback {
                            buffer_name: binding.buffer_name.clone(),
                            rank_zero_only: binding.rank_zero_only,
                        })
                        .collect(),
                    grammar_delivery: g.grammar_delivery,
                    input_bindings: g
                        .input_bindings
                        .iter()
                        .map(|b| {
                            Ok(InputBinding {
                                buffer_name: b.buffer_name.clone(),
                                host_offset: size(b.host_offset)?,
                                nbytes: size(b.nbytes)?,
                            })
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tuning_graphs = build_tuning_graph_descriptors(
            &execution.tuning_graphs,
            &self.names,
            &self.executables,
            &self.completed_early_tuning_graphs,
        )?;
        if execution.persistent_workers.len() > 1 {
            return Err(invalid(
                "at most one persistent worker is supported per rank",
            ));
        }
        let persistent_workers = execution
            .persistent_workers
            .iter()
            .map(|worker| -> Result<PersistentWorkerDescriptor> {
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == worker.graph)
                    .ok_or_else(|| invalid("persistent worker references an unknown graph"))?;
                let stop_flag = worker
                    .stop_flag
                    .as_ref()
                    .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
                let stop_alloc = self.allocation(&stop_flag.allocation)?;
                let stop_flag_offset = size(stop_flag.offset)?;
                if stop_flag_offset % 4 != 0
                    || stop_flag_offset
                        .checked_add(4)
                        .is_none_or(|end| end > stop_alloc.nbytes)
                {
                    return Err(invalid(
                        "persistent worker stop flag offset must be 4-byte aligned and in bounds",
                    ));
                }
                let (metrics_allocation, metrics_offset, metrics_address, metrics_count) =
                    match (worker.metrics.as_ref(), worker.metrics_count) {
                        (None, 0) => (None, 0usize, 0usize, 0usize),
                        (Some(_), 0) => {
                            return Err(invalid(
                                "persistent worker metrics reference requires a positive metrics_count",
                            ));
                        }
                        (None, _) => {
                            return Err(invalid(
                                "persistent worker metrics_count requires a metrics reference",
                            ));
                        }
                        (Some(metrics), count) => {
                            let metrics_alloc = self.allocation(&metrics.allocation)?;
                            let metrics_offset = size(metrics.offset)?;
                            let count = count as usize;
                            let metrics_bytes = count
                                .checked_mul(std::mem::size_of::<u64>())
                                .ok_or_else(|| {
                                    invalid("persistent worker metrics size overflow")
                                })?;
                            if metrics_offset % std::mem::align_of::<u64>() != 0
                                || metrics_offset
                                    .checked_add(metrics_bytes)
                                    .is_none_or(|end| end > metrics_alloc.nbytes)
                            {
                                return Err(invalid(
                                    "persistent worker metrics offset must be 8-byte aligned and in bounds",
                                ));
                            }
                            let address = metrics_alloc
                                .address
                                .checked_add(metrics_offset)
                                .ok_or_else(|| {
                                    invalid("persistent worker metrics address overflow")
                                })?;
                            (Some(metrics.allocation.clone()), metrics_offset, address, count)
                        }
                    };
                Ok(PersistentWorkerDescriptor {
                    worker_sm_count: worker.worker_sm_count,
                    graph: worker.graph.clone(),
                    handle: self.executables[index] as usize,
                    stop_flag_allocation: stop_flag.allocation.clone(),
                    stop_flag_offset,
                    stop_flag_address: stop_alloc.address + stop_flag_offset,
                    metrics_allocation,
                    metrics_offset,
                    metrics_address,
                    metrics_count,
                    control: self.persistent_worker_control(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let async_transfer_channels = self.async_transfer_handles();
        let async_transfers = (!async_transfer_channels.is_empty()).then(|| {
            crate::execution::AsyncTransferHealth::with_pause_mode(std::sync::Arc::new(
                move |allow_paused| {
                    for channel in &async_transfer_channels {
                        if allow_paused {
                            crate::async_transfer::validate_channel_health_paused(
                                channel.name(),
                                channel.rank(),
                                channel.state(),
                                channel.fatal_error(),
                            )?;
                        } else {
                            crate::async_transfer::validate_channel_health(
                                channel.name(),
                                channel.rank(),
                                channel.state(),
                                channel.fatal_error(),
                            )?;
                        }
                    }
                    Ok(())
                },
            ))
        });
        let manifest = ExecutionManifest {
            #[cfg(feature = "runtime-core")]
            cluster,
            tuning_graphs,
            persistent_workers,
            collectives: None,
            async_transfers,
            engram: None,
            grammar_delivery: self.grammar_delivery.clone(),
            cache: self.cache.clone(),
            shared_host_kv: self
                .shared_cache_plan
                .as_ref()
                .and_then(|plan| plan.shared_host_kv.clone()),
            copy_gate: None,
            offload: None,
            abi_version: execution.abi_version,
            completion_token_capacity: crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity),
            context: self.execution_context() as usize,
            device: self.device,
            max_active: size(execution.max_active)?,
            input_frame_bytes: size(execution.input_frame_bytes)?,
            buffers,
            graphs,
            async_transfer_channels: execution.async_transfers.len(),
            queued_upload_module: self.modules.iter()
                .find(|(name, _)| crate::queued_copy::is_module_name(name))
                .map(|(_, handle)| *handle as usize),
            peer_copy_graphs,
            video_outputs: Vec::new(),
            audio_output_graphs: Vec::new(),
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_filtering_omits_completed_early_tuning_graphs_and_keeps_deferred_ones() {
        let tuning = vec![
            wire::TuningGraph {
                name: "w4a8_repack".into(),
                outputs: vec!["repack_ready".into()],
                status_buffer: "repack_status".into(),
            },
            wire::TuningGraph {
                name: "peer_tuner".into(),
                outputs: vec!["peer_choice".into()],
                status_buffer: "peer_status".into(),
            },
        ];
        // `w4a8_repack` has already completed and been torn down (not in `names` / `executables`),
        // while `peer_tuner` remains loaded for normal post-transport startup execution.
        let names = vec!["decode1".into(), "peer_tuner".into()];
        let executables = vec![0x1000usize as Handle, 0x2000usize as Handle];
        let completed: HashSet<String> = ["w4a8_repack".into()].into();

        let descriptors =
            build_tuning_graph_descriptors(&tuning, &names, &executables, &completed).unwrap();
        assert_eq!(descriptors.len(), 2);
        assert_eq!(descriptors[0].name, "w4a8_repack");
        assert_eq!(descriptors[0].handle, 0);
        assert!(descriptors[0].completed);
        assert_eq!(descriptors[1].name, "peer_tuner");
        assert_eq!(descriptors[1].handle, 0x2000);
        assert!(!descriptors[1].completed);

        // If `w4a8_repack` was NOT marked completed, referencing its torn-down name fails closed.
        assert!(
            build_tuning_graph_descriptors(&tuning, &names, &executables, &HashSet::new()).is_err()
        );

        // A completed early tuning graph colliding with a still-loaded executable fails closed.
        let colliding_names = vec!["w4a8_repack".into(), "peer_tuner".into()];
        assert!(
            build_tuning_graph_descriptors(&tuning, &colliding_names, &executables, &completed)
                .is_err()
        );

        // Out-of-bounds executables slice fails closed instead of panicking.
        let truncated_execs = vec![0x1000usize as Handle];
        assert!(
            build_tuning_graph_descriptors(&tuning, &names, &truncated_execs, &completed).is_err()
        );
    }
}
