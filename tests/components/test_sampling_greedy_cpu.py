# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Triton-interpreter checks for greedy temperature admission, scoring, and selection."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_interpreted(case: str) -> None:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    env["TRITON_INTERPRET"] = "1"
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def _check_admission() -> None:
    import torch
    import triton

    from ignition.components.sampling import _admission_validate

    capacity, vocab, block = 1, 32, 1024

    def errors_for(temperature):
        count = torch.tensor([1], dtype=torch.int32)
        slots = torch.tensor([0], dtype=torch.int32)
        epochs = torch.tensor([1], dtype=torch.int64)
        params = torch.tensor([[temperature, 1., 0., 1., 0., 0.]], dtype=torch.float32)
        top_k = torch.tensor([0], dtype=torch.int32)
        budget = torch.tensor([10], dtype=torch.int64)
        eos = torch.full((capacity, 8), -1, dtype=torch.int64)
        eos_count = torch.tensor([0], dtype=torch.int32)
        histogram = torch.zeros((capacity, vocab), dtype=torch.int32)
        grammar_enabled = torch.tensor([0], dtype=torch.int32)
        generation = torch.tensor([0], dtype=torch.int64)
        errors = torch.zeros(capacity, dtype=torch.int32)
        _admission_validate[(capacity, triton.cdiv(vocab, block), 1)](
            count, slots, epochs, params, top_k, budget, eos, eos_count, histogram,
            grammar_enabled, generation, errors,
            V=vocab, CAPACITY=capacity, BLOCK=block, SLOTS=capacity,
        )
        return errors.tolist()

    for temperature in (0.0, 1.0, 1.1754943508222875e-38):
        assert errors_for(temperature) == [0], temperature
    for temperature in (-0.1, -0.0, 1e-40, float("nan"), float("inf"), float("-inf")):
        assert errors_for(temperature) == [1], temperature


def _check_greedy() -> None:
    import torch
    import triton

    from ignition.components.sampling import (
        RUNNING, _scores, _scores_row_masks, _select_greedy,
    )

    capacity, vocab, block = 7, 40, 16
    rows = capacity
    words = triton.cdiv(vocab, 32)
    logits = torch.full((rows, vocab), -torch.inf, dtype=torch.float32)
    logits[0, 5] = 10.0
    logits[0, 20] = 10.0
    logits[1, 2] = 8.0
    logits[1, 7] = 6.0
    logits[2, 2] = 9.0
    logits[2, 3] = 5.0
    logits[2, 12] = 5.0
    logits[3, 2] = 1.0
    logits[3, 3] = 2.0
    logits[5, 2] = torch.nan
    logits[5, 3] = 1.0
    logits[6, 4] = 7.0
    scores = torch.empty_like(logits)
    slots = torch.arange(rows, dtype=torch.int32)
    epochs = torch.full((rows,), 5, dtype=torch.int64)
    live = torch.tensor([rows], dtype=torch.int32)
    generation = torch.full((capacity,), 5, dtype=torch.int64)
    status = torch.full((capacity,), RUNNING, dtype=torch.int32)
    counts = torch.zeros((capacity, vocab), dtype=torch.int32)
    counts[1, 2] = 2
    params = torch.zeros((capacity, 6), dtype=torch.float32)
    params[:, 0] = 1.0
    params[:, 3] = 1.0
    params[0, 0] = 0.0
    params[1] = torch.tensor([0.0, 1.0, 0.0, 2.0, 2.0, 1.0])
    params[2, 0] = 0.0
    params[4, 0] = 0.0
    params[5, 0] = 0.0
    params[6, 0] = 0.0
    grammar = torch.full((capacity, words), -1, dtype=torch.int32)
    grammar[2] = 0
    grammar[2, 3 // 32] |= 1 << (3 % 32)
    grammar[2, 12 // 32] |= 1 << (12 % 32)
    grammar[6] = 0
    grammar_enabled = torch.zeros(capacity, dtype=torch.int32)
    grammar_enabled[2] = 1
    grammar_enabled[6] = 1
    grid = (rows, triton.cdiv(vocab, block), 1)

    def greedy_tokens(score_buffer):
        maximum = torch.amax(score_buffer, dim=-1)
        sampled = torch.full((rows,), 99, dtype=torch.int32)
        sampled[3] = 2
        valid = torch.zeros(rows, dtype=torch.bool)
        valid[3] = True
        _select_greedy[(rows, 1, 1)](
            score_buffer, maximum, sampled, valid, slots, epochs, live,
            generation, status, params, V=vocab, BLOCK=block, SLOTS=capacity,
        )
        return sampled.tolist(), valid.tolist()

    _scores[grid](
        logits, scores, slots, epochs, live, generation, status, counts, params,
        grammar, grammar_enabled, V=vocab, WORDS=words, BLOCK=block, SLOTS=capacity,
    )
    assert torch.equal(scores[0], logits[0])
    assert scores[1, 2].item() == 0.0 and scores[1, 7].item() == 6.0
    assert scores[2, 2].item() == -torch.inf
    assert scores[2, 3].item() == 5.0 and scores[2, 12].item() == 5.0
    assert torch.equal(scores[3], logits[3])
    assert not torch.isfinite(scores[4]).any()
    assert torch.isnan(scores[5, 2])
    assert not torch.isfinite(scores[6]).any()
    assert greedy_tokens(scores) == ([5, 7, 3, 2, -1, -1, -1],
                                      [True, True, True, True, False, False, False])

    compact = torch.zeros((2, words), dtype=torch.int32)
    compact[0, 3 // 32] |= 1 << (3 % 32)
    compact[0, 12 // 32] |= 1 << (12 % 32)
    row_mask_index = torch.full((rows,), -1, dtype=torch.int32)
    row_mask_index[2] = 0
    masked_scores = torch.empty_like(logits)
    _scores_row_masks[grid](
        logits, masked_scores, slots, epochs, live, generation, status, counts, params,
        grammar, grammar_enabled, row_mask_index, compact,
        V=vocab, GRAMMAR_WORDS=words, WORDS=words, MAX_MASK_ROWS=2,
        BLOCK=block, SLOTS=capacity,
    )
    assert torch.equal(masked_scores[0], logits[0])
    assert torch.equal(masked_scores[3], logits[3])
    assert not torch.isfinite(masked_scores[6]).any()
    assert greedy_tokens(masked_scores) == ([5, 7, 3, 2, -1, -1, -1],
                                            [True, True, True, True, False, False, False])


def test_interpreted_admission_validate_accepts_zero_and_rejects_invalid_temperature():
    _run_interpreted("admission")


def test_interpreted_scores_and_greedy_select_lowest_id_argmax():
    _run_interpreted("greedy")


if __name__ == "__main__":
    globals()[{"admission": "_check_admission", "greedy": "_check_greedy"}[sys.argv[1]]]()
