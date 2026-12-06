# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Image feature delivery remains scoped to request generations and token positions."""

from types import SimpleNamespace

import torch

from ignition.components.vision_state import PrefillVisionInputs, VisionState


def test_prefill_features_require_matching_generation_and_bounds():
    inputs = SimpleNamespace(token_ids=torch.tensor([7, 99, 99, 0]),
                             row_slot_ids=torch.tensor([1]), row_generations=torch.tensor([12]))
    prefill = PrefillVisionInputs.allocate(4, "cpu")
    state = VisionState(inputs, prefill, SimpleNamespace(capacity=2),
                        image_token=99, features=8, hidden=4)
    state.feature_slot.fill_(1)
    state.generation[1] = 12
    state.count[1] = 2
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, 1, -1]))
    lengths = torch.tensor([3])
    assert state.validate_prefill(inputs.token_ids, lengths)
    state.generation[1] = 11
    assert not state.validate_prefill(inputs.token_ids, lengths)
    state.generation[1] = 12
    prefill.vision_token_indices[2] = 2
    assert not state.validate_prefill(inputs.token_ids, lengths)
    prefill.vision_token_indices[2] = 1
    prefill.vision_token_indices[0] = 0
    assert not state.validate_prefill(inputs.token_ids, lengths)


def test_injection_preserves_text_and_selects_request_features():
    inputs = SimpleNamespace(token_ids=torch.tensor([7, 99, 99]),
                             row_slot_ids=torch.tensor([1]), row_generations=torch.tensor([12]))
    prefill = PrefillVisionInputs.allocate(3, "cpu")
    state = VisionState(inputs, prefill, SimpleNamespace(capacity=2),
                        image_token=99, features=8, hidden=4)
    state.feature_slot.fill_(1)
    state.arena[0].fill_(100)
    state.arena[1, 0].fill_(3)
    state.arena[1, 1].fill_(5)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 1, 0]))
    embedding = torch.ones((3, 4), dtype=torch.bfloat16)
    state.inject(inputs, embedding)
    torch.testing.assert_close(embedding, torch.tensor([[1] * 4, [5] * 4, [3] * 4], dtype=torch.bfloat16))


def test_feature_slots_are_independent_of_request_slots_and_text_needs_none():
    inputs = SimpleNamespace(token_ids=torch.tensor([7, 99]),
                             row_slot_ids=torch.tensor([7]), row_generations=torch.tensor([12]))
    prefill = PrefillVisionInputs.allocate(2, "cpu")
    state = VisionState(inputs, prefill, SimpleNamespace(capacity=8),
                        image_slots=1, image_token=99, features=8, hidden=4)
    assert state.arena.shape == (1, 8, 4)
    state.generation[7], state.count[7] = 12, 1
    state.feature_slot.fill_(0)
    state.arena[0, 0].fill_(3)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0]))
    assert state.validate_prefill(inputs.token_ids, torch.tensor([2]))
    embedding = torch.ones((2, 4), dtype=torch.bfloat16)
    state.inject(inputs, embedding)
    torch.testing.assert_close(embedding, torch.tensor([[1] * 4, [3] * 4], dtype=torch.bfloat16))
    for slot in (-1, 1):
        state.feature_slot.fill_(slot)
        assert not state.validate_prefill(inputs.token_ids, torch.tensor([2]))
    inputs.token_ids.fill_(7)
    prefill.vision_token_indices.fill_(-1)
    state.feature_slot.fill_(-1)
    assert state.validate_prefill(inputs.token_ids, torch.tensor([2]))
    state.inject(inputs, embedding)
    torch.testing.assert_close(embedding, torch.tensor([[1] * 4, [3] * 4], dtype=torch.bfloat16))


def test_unindexed_feature_tokens_remain_text_during_validation_and_injection():
    inputs = SimpleNamespace(token_ids=torch.tensor([7, 99, 99, 99]),
                             row_slot_ids=torch.tensor([1]), row_generations=torch.tensor([12]))
    prefill = PrefillVisionInputs.allocate(4, "cpu")
    state = VisionState(inputs, prefill, SimpleNamespace(capacity=2),
                        image_token=99, features=8, hidden=4)
    state.arena[1, 0].fill_(5)
    # Text-only chunk containing a decoded in-vocab feature token with index -1 needs no slot or generation.
    state.feature_slot.fill_(-1)
    state.generation[1] = 0
    state.count[1] = 0
    prefill.vision_token_indices.copy_(torch.tensor([-1, -1, -1, -1]))
    assert state.validate_prefill(inputs.token_ids, torch.tensor([4]))
    text_embedding = torch.tensor([[1] * 4, [2] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16)
    state.inject(inputs, text_embedding)
    torch.testing.assert_close(
        text_embedding,
        torch.tensor([[1] * 4, [2] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16),
    )

    # Mixed chunk with both an indexed image feature and an unindexed decoded feature token.
    state.feature_slot.fill_(1)
    state.generation[1] = 12
    state.count[1] = 1
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, -1, -1]))
    assert state.validate_prefill(inputs.token_ids, torch.tensor([3]))
    mixed_embedding = torch.tensor([[1] * 4, [2] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16)
    state.inject(inputs, mixed_embedding)
    torch.testing.assert_close(
        mixed_embedding,
        torch.tensor([[1] * 4, [5] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16),
    )

    # Indices below -1 and indices outside arena capacity are rejected.
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, -2, -1]))
    assert not state.validate_prefill(inputs.token_ids, torch.tensor([3]))
    state.count[1] = 16
    prefill.vision_token_indices.copy_(torch.tensor([-1, 8, -1, -1]))
    assert not state.validate_prefill(inputs.token_ids, torch.tensor([3]))

    # Stale nonnegative tail indices do not overwrite embeddings when no feature slot is bound.
    state.feature_slot.fill_(-1)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0, -1, 0]))
    untouched = torch.tensor([[1] * 4, [2] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16)
    state.inject(inputs, untouched)
    torch.testing.assert_close(
        untouched,
        torch.tensor([[1] * 4, [2] * 4, [3] * 4, [4] * 4], dtype=torch.bfloat16),
    )


def test_index_only_vision_state_without_image_token():
    inputs = SimpleNamespace(token_ids=torch.tensor([7, 42]),
                             row_slot_ids=torch.tensor([0]), row_generations=torch.tensor([5]))
    prefill = PrefillVisionInputs.allocate(2, "cpu")
    state = VisionState(inputs, prefill, SimpleNamespace(capacity=2), features=4, hidden=4)
    state.feature_slot.fill_(0)
    state.generation[0] = 5
    state.count[0] = 1
    state.arena[0, 0].fill_(9)
    prefill.vision_token_indices.copy_(torch.tensor([-1, 0]))
    assert state.validate_prefill(inputs.token_ids, torch.tensor([2]))
    embedding = torch.ones((2, 4), dtype=torch.bfloat16)
    state.inject(inputs, embedding)
    torch.testing.assert_close(embedding, torch.tensor([[1] * 4, [9] * 4], dtype=torch.bfloat16))
