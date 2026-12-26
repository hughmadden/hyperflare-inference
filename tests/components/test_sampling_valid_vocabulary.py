# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Valid-vocabulary sampling limits reject padded columns without CUDA."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from ignition.components.sampling import PreparedSampling, _resolve_valid_vocabulary


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_valid_vocabulary_default_validation_and_signature():
    assert inspect.signature(PreparedSampling.__init__).parameters["valid_vocabulary"].default is None
    assert _resolve_valid_vocabulary(None, 248320) == 248320
    assert _resolve_valid_vocabulary(248077, 248320) == 248077
    assert _resolve_valid_vocabulary(1, 1) == 1
    for invalid in (0, -1, 248321, True, False, 1.0, "248077"):
        with pytest.raises(ValueError, match="valid_vocabulary"):
            _resolve_valid_vocabulary(invalid, 248320)
        with pytest.raises(ValueError, match="valid_vocabulary"):
            PreparedSampling(torch.zeros((1, 248320)), None, None, None, None, None, None, None,
                             valid_vocabulary=invalid)


def test_scores_kernel_masks_padded_vocabulary_columns_on_cpu():
    code = """
import torch
from ignition.components.sampling import _scores
from tests.components.sampling_score_reference import scores_reference

V, WORDS, BLOCK, SLOTS = 8, 1, 8, 4
logits = torch.tensor([
    [1., 2., 3., 4., 5., 100., 200., 300.],
    [2., 1., 0., -1., -2., 400., 500., 600.],
], dtype=torch.float32)
slots = torch.tensor([0, 1], dtype=torch.int32)
epochs = torch.tensor([1, 1], dtype=torch.int64)
live = torch.tensor([2], dtype=torch.int32)
generation = torch.tensor([1, 1, 0, 0], dtype=torch.int64)
status = torch.tensor([1, 1, 0, 0], dtype=torch.int32)
counts = torch.zeros((4, V), dtype=torch.int32)
params = torch.zeros((4, 6), dtype=torch.float32)
params[:, 0] = 1.
params[:, 3] = 1.
grammar = torch.zeros((4, WORDS), dtype=torch.int32)
grammar_enabled = torch.zeros(4, dtype=torch.int32)

def run(kernel, valid):
    output = torch.full_like(logits, 42.)
    kernel[(2, 1)](logits, output, slots, epochs, live, generation, status, counts, params,
                   grammar, grammar_enabled, V=V, VALID=valid, WORDS=WORDS, BLOCK=BLOCK, SLOTS=SLOTS)
    return output

# Default None resolves to vocab_size and preserves the unconditional oracle bit-for-bit.
for valid in (V,):
    candidate = run(_scores, valid)
    reference = run(scores_reference, valid)
    assert torch.equal(candidate.view(torch.int32), reference.view(torch.int32))
    assert candidate[0, 5:].tolist() == [100., 200., 300.]

# Padded columns at or above valid_vocabulary are -inf even with much larger logits.
restricted = run(_scores, 5)
reference = run(scores_reference, 5)
assert torch.equal(restricted.view(torch.int32), reference.view(torch.int32))
assert torch.equal(restricted[:, :5], logits[:, :5])
assert torch.isneginf(restricted[:, 5:]).all()

# Grammar enablement must not restore masked padded columns.
grammar.fill_(-1)
grammar_enabled.fill_(1)
restricted_grammar = run(_scores, 5)
assert torch.equal(restricted_grammar[:, :5], logits[:, :5])
assert torch.isneginf(restricted_grammar[:, 5:]).all()
"""
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_prepared_logprobs_valid_vocabulary_masks_padded_columns():
    from ignition.components.logprobs import PreparedLogprobs

    assert inspect.signature(PreparedLogprobs.__init__).parameters["valid_vocabulary"].default is None
    code = """
import math
import torch
from ignition.components.completion import EMITTED_COUNT_FIELD, VECTOR_TOKENS_FIELD
from ignition.components.logprobs import _statistics, _normalization, _candidates, _finish, _sort_pair

dev = "cuda" if torch.cuda.is_available() else "cpu"
V, VALID_V, WIDTH, TILES, SLOTS, FIELDS, BLOCK, CAND, TOP, IDS = 8, 5, 1, 1, 2, VECTOR_TOKENS_FIELD + 4, 8, 4, 3, 4
# Huge logits in padded columns [5, 6, 7] MUST NOT contaminate LSE or top-k rankings!
logits = torch.tensor([[[1., 2., 3., 4., 5., 100., 200., 300.]]], dtype=torch.float32, device=dev)
records = torch.zeros((2, SLOTS, FIELDS), dtype=torch.int64, device=dev)
records[0, 0, 0] = 1   # active epoch
records[0, 0, EMITTED_COUNT_FIELD] = 1   # emitted token count
records[0, 0, VECTOR_TOKENS_FIELD] = 4   # chosen token = 4
frame = torch.tensor([0], dtype=torch.int32, device=dev)
requested = torch.tensor([1, 0], dtype=torch.int32, device=dev)
slots = torch.tensor([0], dtype=torch.int32, device=dev)
epochs = torch.tensor([1], dtype=torch.int64, device=dev)
live = torch.tensor([1], dtype=torch.int32, device=dev)
stats = torch.zeros((1, WIDTH, TILES, 2), dtype=torch.float32, device=dev)
lse = torch.zeros((1, WIDTH), dtype=torch.float32, device=dev)
keys = torch.zeros((1, WIDTH, TILES, CAND), dtype=torch.uint64, device=dev)
output = torch.zeros((2, SLOTS, 1, 2 * (1 + TOP)), dtype=torch.int32, device=dev)
token_ids = torch.zeros((SLOTS, IDS), dtype=torch.int32, device=dev)
counts = torch.zeros((SLOTS,), dtype=torch.int32, device=dev)

_statistics[(1, 1, 1)](logits, records, frame, requested, slots, epochs, live, stats,
                       V=V, VALID_V=VALID_V, width=WIDTH, TILES=TILES, SLOTS=SLOTS, FIELDS=FIELDS, BLOCK=BLOCK)
_normalization[(1, 1, 1)](records, frame, requested, slots, epochs, live, stats, lse,
                          width=WIDTH, TILES=TILES, SLOTS=SLOTS, FIELDS=FIELDS, BLOCK=1)
_candidates[(1, 1, 1)](logits, records, frame, requested, slots, epochs, live, lse, keys,
                       V=V, VALID_V=VALID_V, width=WIDTH, TILES=TILES, SLOTS=SLOTS, FIELDS=FIELDS, BLOCK=BLOCK, CANDIDATES=CAND)
_finish[(1, 1, 1)](logits, records, frame, requested, slots, epochs, live, lse, keys, output, token_ids, counts,
                   V=V, VALID_V=VALID_V, width=WIDTH, TILES=TILES, SLOTS=SLOTS, FIELDS=FIELDS, BLOCK=4,
                   CANDIDATES=CAND, TOP=TOP, IDS=IDS, OUTPUT_TOKENS=1, OUTPUT_FIELDS=2 * (1 + TOP), PAIR_FIELDS=2)

expected_lse = torch.logsumexp(logits[0, 0, :VALID_V], dim=-1).item()
assert abs(lse[0, 0].item() - expected_lse) < 1e-5, (lse[0, 0].item(), expected_lse)
chosen_lp = output[0, 0, 0, 1].view(torch.float32).item()
assert abs(chosen_lp - (5.0 - expected_lse)) < 1e-5, (chosen_lp, 5.0 - expected_lse)
top_ids = [int(output[0, 0, 0, 2 + 2 * i].item()) for i in range(TOP)]
assert top_ids == [4, 3, 2], f"padded columns leaked into top_logprobs: {top_ids}"
"""
    import torch
    env = os.environ.copy()
    if not torch.cuda.is_available():
        env["TRITON_INTERPRET"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing}" if existing else str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
