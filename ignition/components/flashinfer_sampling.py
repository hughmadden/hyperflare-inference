# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace FlashInfer sampling operators with explicit persistent workspace inputs."""

import torch

_DEFAULT_TOP_K_ROW_STATES_BYTES = 1024 * 1024


def _load_sm89_pigeonhole():
    try:
        from b12x import sampling as b12x_sampling
    except Exception:
        try:
            from flashinfer.experimental.b12x import sampling as b12x_sampling
        except Exception:
            return None
    return b12x_sampling


def top_k_row_states_workspace_size(rows, vocabulary, device=None):
    """Reserve workspace covering both FlashInfer row states and SM89 pigeonhole slices."""
    size = _DEFAULT_TOP_K_ROW_STATES_BYTES
    b12x_sampling = _load_sm89_pigeonhole()
    if b12x_sampling is not None and b12x_sampling.is_sm89_pigeonhole_topk_supported(device):
        size = max(size, b12x_sampling.sm89_pigeonhole_topk_workspace_bytes(rows, vocabulary))
    return size


def use_sm89_pigeonhole_topk(logits, top_k, row_states):
    """Return True when the SM89 1-pass uint4 pigeonhole top-k fast path is eligible."""
    b12x_sampling = _load_sm89_pigeonhole()
    if b12x_sampling is None:
        return False
    if not b12x_sampling.is_sm89_pigeonhole_topk_supported(logits.device):
        return False
    if logits.ndim != 2 or not logits.is_contiguous():
        return False
    if logits.dtype not in (torch.float32, torch.bfloat16):
        return False
    if (
        top_k is None
        or top_k.ndim != 1
        or top_k.dtype != torch.int32
        or not top_k.is_contiguous()
        or top_k.shape[0] != logits.shape[0]
    ):
        return False
    needed = b12x_sampling.sm89_pigeonhole_topk_workspace_bytes(logits.shape[0], logits.shape[1])
    if row_states.numel() * row_states.element_size() < needed:
        return False
    return True


def _sampling():
    from flashinfer import sampling

    return sampling


def device_support_pdl(device):
    from flashinfer.utils import device_support_pdl as _device_support_pdl

    return _device_support_pdl(device)


def probability_filter_workspace_size(rows, vocabulary):
    return _sampling()._top_p_renorm_workspace_size(rows, vocabulary, True)


def probability_filter_workspace(rows, vocabulary, device):
    """Reserve FlashInfer's deterministic top-p workspace before graph capture."""
    return torch.empty(probability_filter_workspace_size(rows, vocabulary),
                       dtype=torch.uint8, device=device)


@torch.compiler.allow_in_graph
def filter_probabilities_out(logits, top_k, top_p, row_states, softmax_workspace,
                             output, top_p_workspace):
    """Consume prepared scores and write filtered probabilities into caller storage."""
    module = _sampling().get_sampling_module()
    if use_sm89_pigeonhole_topk(logits, top_k, row_states):
        torch.ops.b12x.sm89_pigeonhole_topk_mask_logits_inplace(logits, top_k, row_states)
    else:
        torch.ops.flashinfer.top_k_mask_logits_out(logits, logits, top_k, 0, row_states)
    probabilities = module.softmax(softmax_workspace, logits, None, 1.,
                                   device_support_pdl(logits.device))
    torch.ops.flashinfer.top_p_renorm_probs_out(
        probabilities, output, top_p, 0., True, top_p_workspace)


@torch.compiler.allow_in_graph
def sample_probabilities(probabilities, seed, offset, return_valid=False):
    return _sampling().sampling_from_probs(probabilities, seed=seed, offset=offset,
                                           deterministic=True, check_nan=False, return_valid=return_valid)


@torch.compiler.allow_in_graph
def sample_probabilities_out(probabilities, samples, valid, seed, offset, *, row_independent_rng=False):
    """Sample every row in one launch directly into caller-owned output buffers."""
    _sampling().get_sampling_module()
    torch.ops.flashinfer.sampling_from_probs_out(
        probabilities, samples, valid, None, True, seed, 0, offset, 0, row_independent_rng
    )


@torch.compiler.allow_in_graph
def verify_chain(draft_probs, draft_ids, target_probs, accepted, emitted, seed, offset):
    # Each row draws from its own seed and offset only, so its tokens do not depend on its batch slot.
    return _sampling().chain_speculative_sampling(draft_probs, draft_ids, target_probs,
        accepted, emitted, deterministic=True, seed=seed, offset=offset, row_independent_rng=True)
