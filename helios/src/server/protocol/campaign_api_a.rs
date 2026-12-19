/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Campaign API-A protocol regression tests.

use super::*;
use serde_json::json;

fn messages_context_management(edits: Value) -> Value {
    json!({
        "model": "campaign-model",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "context_management": {"edits": edits}
    })
}

#[test]
fn t036_anthropic_context_management_accepts_legacy_clear_thinking_edits() {
    for edits in [
        json!([{"type": "clear_thinking_20250929", "keep": "none"}]),
        json!([{"type": "clear_thinking_20250929", "keep": {"type": "thinking_turns", "value": 1}}]),
        json!([{"type": "clear_thinking_20260101", "keep": "all"}]),
        json!([{"type": "clear_thinking_20251015", "keep": "all"}]),
    ] {
        let decoded = decode(
            Protocol::Messages,
            messages_context_management(edits.clone()),
            false,
        )
        .unwrap_or_else(|error| panic!("context_management edits {edits} rejected: {error}"));
        assert!(decoded.request.options.output_limit.is_some());
    }

    // Unknown edit families remain refused rather than silently ignored.
    for edits in [
        json!([{"type": "clear_tool_uses_20250919", "keep": "all"}]),
        json!([{"type": "unknown_edit", "keep": "none"}]),
    ] {
        assert!(
            decode(
                Protocol::Messages,
                messages_context_management(edits.clone()),
                false,
            )
            .is_err(),
            "unknown context_management edits {edits} should remain rejected"
        );
    }
}
