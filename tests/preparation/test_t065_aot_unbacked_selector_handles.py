# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""T065 / DSF-B065: AOT unbacked sources must include indexed *_handles lists."""

from __future__ import annotations

import torch

from ignition.preparation import aot


class _SelectorHandlesForward:
    def __init__(self, handle: int):
        self.x = torch.ones(4, dtype=torch.float32)
        self.out = torch.empty(4, dtype=torch.float32)
        self.selector_handles = [handle]

    def __call__(self):
        self.out.copy_(self.x + self.selector_handles[0])
        return self.out


def test_t065_aot_unbacked_sources_ignores_changed_selector_handles():
    first = _SelectorHandlesForward(28538)
    compiled = aot.aot_forward(first, options={"compile_threads": 1})
    out_first = compiled(first)
    torch.testing.assert_close(out_first, first.x + 28538, rtol=0, atol=0)

    second = _SelectorHandlesForward(11117)
    out_second = compiled(second)
    torch.testing.assert_close(out_second, second.x + 11117, rtol=0, atol=0)
