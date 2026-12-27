/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native Rust RDMA proxy for multi-host RoCE collectives (32-bit sequence ABIs 9/10/11/14
//! and 64-bit sequence ABI 15).

pub mod abi;
#[cfg(feature = "roce")]
pub mod engine;
#[cfg(feature = "roce")]
pub mod verbs;

#[cfg(all(test, feature = "roce"))]
mod tests;

pub use abi::{
    ROCE_ABI_VERSION, ROCE_ABI_VERSION_V14, ROCE_ABI_VERSION_V15, ROCE_BLOB_BYTES,
    ROCE_CTRL_BYTES, ROCE_CTRL_BYTES_V14, ROCE_CTRL_BYTES_V15, ROCE_DEFAULT_LANES, RoceBlob,
    RoceLayout, RoceSeqAbi, roce_layout_for_abi,
};
#[cfg(feature = "roce")]
pub use engine::{HUB_SPOKE_WATCHDOG_TIMEOUT, PeerLayout, RoceProxy};
#[cfg(feature = "roce")]
pub use verbs::{LiveVerbs, VerbsBackend, ensure_libibverbs};
