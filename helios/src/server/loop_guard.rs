/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Toggleable repetition loop guard for the reasoning (`<think>`) channel.

use serde::{Deserialize, Serialize};
use std::{collections::VecDeque, fmt, str::FromStr};

/// Policy applied when a degenerate token cycle is detected inside the reasoning channel.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThinkingLoopGuardMode {
    /// Disabled (default).
    #[default]
    Off,
    /// Disable host copy-drafting for the request on loop detection without injecting tokens.
    #[serde(alias = "dampen_copy")]
    DampenCopy,
    /// Disable copy-drafting and force-close reasoning (`</think>`) on loop detection.
    Close,
    /// Like `DampenCopy`, but active only for greedy decoding (`temperature == 0.0`).
    #[serde(alias = "greedy_dampen_copy")]
    GreedyDampenCopy,
    /// Like `Close`, but active only for greedy decoding (`temperature == 0.0`).
    #[serde(alias = "greedy_close")]
    GreedyClose,
}

impl ThinkingLoopGuardMode {
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::DampenCopy => "dampen-copy",
            Self::Close => "close",
            Self::GreedyDampenCopy => "greedy-dampen-copy",
            Self::GreedyClose => "greedy-close",
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn is_close(self) -> bool {
        matches!(self, Self::Close | Self::GreedyClose)
    }

    pub const fn greedy_only(self) -> bool {
        matches!(self, Self::GreedyDampenCopy | Self::GreedyClose)
    }
}

impl fmt::Display for ThinkingLoopGuardMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_cli_str())
    }
}

impl FromStr for ThinkingLoopGuardMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "off" => Ok(Self::Off),
            "dampen-copy" => Ok(Self::DampenCopy),
            "close" => Ok(Self::Close),
            "greedy-dampen-copy" => Ok(Self::GreedyDampenCopy),
            "greedy-close" => Ok(Self::GreedyClose),
            _ => Err(format!(
                "invalid thinking_loop_guard {s:?}: expected one of off, dampen-copy, close, greedy-dampen-copy, greedy-close"
            )),
        }
    }
}

/// Parse an `ALIAS=MODE` specification for `--alias-thinking-loop-guard`.
pub fn parse_alias_thinking_loop_guard(
    spec: &str,
) -> Result<(String, ThinkingLoopGuardMode), String> {
    let (alias, mode) = spec.split_once('=').ok_or_else(|| {
        format!("invalid --alias-thinking-loop-guard {spec:?}: expected ALIAS=MODE")
    })?;
    let alias = alias.trim();
    if alias.is_empty() {
        return Err(format!(
            "invalid --alias-thinking-loop-guard {spec:?}: alias name must not be empty"
        ));
    }
    let mode = ThinkingLoopGuardMode::from_str(mode)?;
    Ok((alias.to_owned(), mode))
}

/// Bounded suffix-period detector for degenerate loops inside the reasoning channel.
pub(crate) struct ThinkingLoopDetector {
    window: VecDeque<u32>,
    triggered: bool,
    since_check: usize,
}

impl ThinkingLoopDetector {
    pub(crate) const MAX_WINDOW: usize = 512;
    pub(crate) const MAX_PERIOD: usize = 128;
    pub(crate) const MIN_REPEAT_TOKENS: usize = 128;
    pub(crate) const MIN_LONG_PERIOD_REPEATS: usize = 4;
    pub(crate) const CHECK_STRIDE: usize = 8;

    pub(crate) fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(Self::MAX_WINDOW),
            triggered: false,
            since_check: 0,
        }
    }

    pub(crate) fn is_triggered(&self) -> bool {
        self.triggered
    }

    /// Observe one accepted token. Returns `true` at most once when a thinking-channel
    /// repetition cycle is detected.
    pub(crate) fn observe(&mut self, token: u32, in_thinking: bool) -> bool {
        if self.triggered {
            return false;
        }
        if !in_thinking {
            self.window.clear();
            self.since_check = 0;
            return false;
        }
        if self.window.len() == Self::MAX_WINDOW {
            self.window.pop_front();
        }
        self.window.push_back(token);
        self.since_check += 1;
        if self.window.len() < Self::MIN_REPEAT_TOKENS || self.since_check < Self::CHECK_STRIDE {
            return false;
        }
        self.since_check = 0;
        let n = self.window.len();
        let max_period = Self::MAX_PERIOD.min(n / 2);
        for p in 1..=max_period {
            let mut matched = 0usize;
            while matched + p < n
                && self.window[n - 1 - matched] == self.window[n - 1 - matched - p]
            {
                matched += 1;
            }
            let covered = matched + p;
            let detected = if p < 8 {
                covered >= Self::MIN_REPEAT_TOKENS
            } else {
                (1 + matched / p) >= Self::MIN_LONG_PERIOD_REPEATS
                    && covered >= Self::MIN_REPEAT_TOKENS
            };
            if detected {
                self.triggered = true;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_helpers_and_parsing_accept_kebab_snake_and_case_variants() {
        assert_eq!(ThinkingLoopGuardMode::default(), ThinkingLoopGuardMode::Off);
        assert!(!ThinkingLoopGuardMode::Off.is_enabled());
        assert!(!ThinkingLoopGuardMode::Off.is_close());
        assert!(!ThinkingLoopGuardMode::Off.greedy_only());

        assert!(ThinkingLoopGuardMode::DampenCopy.is_enabled());
        assert!(!ThinkingLoopGuardMode::DampenCopy.is_close());
        assert!(!ThinkingLoopGuardMode::DampenCopy.greedy_only());

        assert!(ThinkingLoopGuardMode::Close.is_enabled());
        assert!(ThinkingLoopGuardMode::Close.is_close());
        assert!(!ThinkingLoopGuardMode::Close.greedy_only());

        assert!(ThinkingLoopGuardMode::GreedyDampenCopy.is_enabled());
        assert!(!ThinkingLoopGuardMode::GreedyDampenCopy.is_close());
        assert!(ThinkingLoopGuardMode::GreedyDampenCopy.greedy_only());

        assert!(ThinkingLoopGuardMode::GreedyClose.is_enabled());
        assert!(ThinkingLoopGuardMode::GreedyClose.is_close());
        assert!(ThinkingLoopGuardMode::GreedyClose.greedy_only());

        for (raw, expected) in [
            ("off", ThinkingLoopGuardMode::Off),
            ("OFF", ThinkingLoopGuardMode::Off),
            ("dampen-copy", ThinkingLoopGuardMode::DampenCopy),
            ("dampen_copy", ThinkingLoopGuardMode::DampenCopy),
            ("DAMPEN_COPY", ThinkingLoopGuardMode::DampenCopy),
            ("close", ThinkingLoopGuardMode::Close),
            ("Close", ThinkingLoopGuardMode::Close),
            ("greedy-dampen-copy", ThinkingLoopGuardMode::GreedyDampenCopy),
            ("greedy_dampen_copy", ThinkingLoopGuardMode::GreedyDampenCopy),
            ("Greedy_Dampen-Copy", ThinkingLoopGuardMode::GreedyDampenCopy),
            ("greedy-close", ThinkingLoopGuardMode::GreedyClose),
            ("greedy_close", ThinkingLoopGuardMode::GreedyClose),
            (" GREEDY_CLOSE ", ThinkingLoopGuardMode::GreedyClose),
        ] {
            let parsed = ThinkingLoopGuardMode::from_str(raw).unwrap();
            assert_eq!(parsed, expected, "raw={raw:?}");
            assert_eq!(parsed.to_string(), expected.as_cli_str());
        }

        // JSON round-trip and snake_case deserialization aliases.
        for mode in [
            ThinkingLoopGuardMode::Off,
            ThinkingLoopGuardMode::DampenCopy,
            ThinkingLoopGuardMode::Close,
            ThinkingLoopGuardMode::GreedyDampenCopy,
            ThinkingLoopGuardMode::GreedyClose,
        ] {
            let serialized = serde_json::to_string(&mode).unwrap();
            assert_eq!(serialized, format!("\"{}\"", mode.as_cli_str()));
            assert_eq!(
                serde_json::from_str::<ThinkingLoopGuardMode>(&serialized).unwrap(),
                mode
            );
        }
        assert_eq!(
            serde_json::from_str::<ThinkingLoopGuardMode>("\"dampen_copy\"").unwrap(),
            ThinkingLoopGuardMode::DampenCopy
        );
        assert_eq!(
            serde_json::from_str::<ThinkingLoopGuardMode>("\"greedy_dampen_copy\"").unwrap(),
            ThinkingLoopGuardMode::GreedyDampenCopy
        );
        assert_eq!(
            serde_json::from_str::<ThinkingLoopGuardMode>("\"greedy_close\"").unwrap(),
            ThinkingLoopGuardMode::GreedyClose
        );

        for invalid in ["", "   ", "on", "true", "dampen", "greedy", "close-now"] {
            assert!(
                ThinkingLoopGuardMode::from_str(invalid).is_err(),
                "expected invalid mode for {invalid:?}"
            );
        }
    }

    #[test]
    fn parse_alias_thinking_loop_guard_validates_format() {
        assert_eq!(
            parse_alias_thinking_loop_guard("DeepSeek-V4.1-Flash=greedy_close").unwrap(),
            (
                "DeepSeek-V4.1-Flash".to_owned(),
                ThinkingLoopGuardMode::GreedyClose
            )
        );
        assert_eq!(
            parse_alias_thinking_loop_guard("alias-a=dampen-copy").unwrap(),
            ("alias-a".to_owned(), ThinkingLoopGuardMode::DampenCopy)
        );
        for invalid in [
            "missing-equals",
            "=close",
            "   =close",
            "alias=",
            "alias=bogus",
        ] {
            assert!(
                parse_alias_thinking_loop_guard(invalid).is_err(),
                "expected invalid alias spec for {invalid:?}"
            );
        }
    }

    #[test]
    fn detector_catches_single_token_stutter_and_triggers_at_most_once() {
        let mut detector = ThinkingLoopDetector::new();
        for i in 0..127 {
            assert!(!detector.observe(42, true), "early trigger at i={i}");
        }
        assert!(detector.observe(42, true), "expected trigger at token 128");
        assert!(detector.is_triggered());
        // Must never trigger a second time.
        for _ in 0..256 {
            assert!(!detector.observe(42, true));
        }
    }

    #[test]
    fn detector_catches_short_cycle_p4_32_repeats() {
        let mut detector = ThinkingLoopDetector::new();
        let cycle = [10u32, 20, 30, 40];
        let mut triggered_at = None;
        for i in 0..128 {
            if detector.observe(cycle[i % cycle.len()], true) {
                triggered_at = Some(i + 1);
            }
        }
        assert_eq!(triggered_at, Some(128));
    }

    #[test]
    fn detector_catches_long_sentence_cycle_p32_4_repeats_but_not_3() {
        // 3 repeats of p=32 after non-repeating prefix must NOT trigger.
        let mut det3 = ThinkingLoopDetector::new();
        for i in 0..64u32 {
            assert!(!det3.observe(10_000 + i, true));
        }
        for _ in 0..3 {
            for j in 0..32u32 {
                assert!(!det3.observe(100 + j, true));
            }
        }
        assert!(!det3.is_triggered());

        // 4 repeats of p=32 (128 tokens) MUST trigger.
        let mut det4 = ThinkingLoopDetector::new();
        let mut triggered_at = None;
        for rep in 0..4 {
            for j in 0..32u32 {
                if det4.observe(100 + j, true) {
                    triggered_at = Some(rep * 32 + j as usize + 1);
                }
            }
        }
        assert_eq!(triggered_at, Some(128));
    }

    #[test]
    fn detector_has_zero_false_positives_on_non_repeating_prose_and_code() {
        let mut detector = ThinkingLoopDetector::new();
        // Mix of unique tokens with occasional realistic repeated punctuation/indent tokens.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for step in 0..2048u32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let tok = if step % 17 == 0 {
                7 // common newline/space token
            } else {
                100 + ((state >> 32) as u32 % 50_000)
            };
            assert!(
                !detector.observe(tok, true),
                "false positive on realistic stream at step {step}"
            );
        }
        assert!(!detector.is_triggered());
    }

    #[test]
    fn detector_resets_buffer_when_leaving_thinking_channel() {
        let mut detector = ThinkingLoopDetector::new();
        // Push 100 identical tokens inside thinking.
        for _ in 0..100 {
            assert!(!detector.observe(99, true));
        }
        // Leave thinking channel -> clears window.
        assert!(!detector.observe(99, false));
        // Push another 100 identical tokens inside thinking -> still below 128!
        for _ in 0..100 {
            assert!(!detector.observe(99, true));
        }
        assert!(!detector.is_triggered());
        // 28 more identical tokens -> now reaches 128 and triggers.
        for _ in 0..27 {
            assert!(!detector.observe(99, true));
        }
        assert!(detector.observe(99, true));
    }
}
