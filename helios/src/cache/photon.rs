/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Flare-PHOTON runtime cache contracts, asymmetric page-pool accounting, and
//! D-03 variant prefix-cache isolation helpers.

use crate::Result;

/// Canonical submission-row core parameter name matching `hyperflare_recipes.components.photon`.
pub const PHOTON_MODE_PARAMETER: &str = "photon_mode";

/// Level-2 BVH summary bytes per 64-token QSA page per active layer for outward-rounded BF16
/// summaries (`3 * 128 * 2 B` BF16 `k_min/k_max/k_mean` + `4 B` FP32 `radius` + `4 B` FP32
/// `max_norm` + `4 B` INT32 `valid_groups` = 780 B).
pub const PHOTON_BVH_SUMMARY_BYTES_PER_PAGE: u64 = 780;

/// Wave 2 Two-Stage Ball-then-INT8-Box L2 BVH summary bytes per 64-token QSA page per layer
/// (`128 * 2 B` BF16 `k_mean` + `4 B` FP32 `radius` = 260 B Stage A + `2 * 128 B` INT8 box +
/// `8 B` scales/valid = 264 B Stage B -> 524 B total).
pub const PHOTON_BVH_TWO_STAGE_BYTES_PER_PAGE: u64 = 524;

/// Valid discrete runtime encodings for `core_parameters.photon_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PhotonMode {
    /// Guaranteed 0-ULP stock execution bypass.
    Off = 0,
    /// Pillar 1: 2-level dual-bound PHOTON-BVH hierarchical QSA page indexer.
    Index = 1,
    /// Pillars 1 + 2: BVH index + HybridDiag norm-calibrated B:1 far-KV on intermediate looped layers.
    HybridKv = 2,
    /// Pillars 1 + 2 + 3: BVH + HybridDiag + guarded Vision-protected salience prefill.
    Full = 3,
}

impl PhotonMode {
    /// Parses a finite integral FP32 `core_parameters.photon_mode` value (fail-closed).
    pub fn from_core_parameter(value: f32) -> Result<Self> {
        if !value.is_finite() {
            return Err("photon_mode must be a finite number".into());
        }
        let canonical = crate::model::contract::canonical_core_parameter(value);
        if canonical == 0.0 {
            Ok(Self::Off)
        } else if canonical == 1.0 {
            Ok(Self::Index)
        } else if canonical == 2.0 {
            Ok(Self::HybridKv)
        } else if canonical == 3.0 {
            Ok(Self::Full)
        } else {
            Err(format!(
                "unsupported photon_mode {canonical}; expected an integer in {{0, 1, 2, 3}}"
            )
            .into())
        }
    }

    pub const fn as_f32(self) -> f32 {
        (self as u8) as f32
    }

    pub const fn uses_bvh_index(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn uses_hybrid_kv(self) -> bool {
        matches!(self, Self::HybridKv | Self::Full)
    }

    pub const fn uses_guarded_prefill(self) -> bool {
        matches!(self, Self::Full)
    }
}

/// Exact asymmetric page-pool byte accounting for Flare-PHOTON hybrid exact/far-KV pools.
///
/// Explicitly separates compressible `main_k + main_v` KV bytes (`32,768 B` TP2 / `65,536 B` TP1
/// on Qwen4-35B) from QSA's already-4:1 `compressed_k_cache` selector plane (`4,096 B`), matching
/// `hyperflare_recipes.recipes.qwen38.recipe.PhotonParameters.adjust_rank_costs` byte-for-byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhotonPageBudget {
    pub mode: PhotonMode,
    pub exact_layers: usize,
    pub compressed_far_layers: usize,
    pub compression_ratio: usize,
    /// Compressible 1:1 `main_k + main_v` bytes per 64-token page per layer (`32,768 B` TP2).
    pub main_kv_bytes_per_layer_page: u64,
    /// Uncompressed Level-1 selector bytes per 64-token page per layer (`4,096 B` for Qwen4 QSA; `0` for dense GQA).
    pub selector_bytes_per_layer_page: u64,
    /// Level-2 BVH summary bytes per 64-token page per active layer (`780 B` BF16 / `524 B` two-stage).
    pub bvh_summary_bytes_per_layer_page: u64,
}

impl PhotonPageBudget {
    pub fn validate(&self) -> Result<()> {
        if self.exact_layers == 0 && self.compressed_far_layers == 0 {
            return Err("PhotonPageBudget requires at least one attention layer".into());
        }
        if !matches!(self.compression_ratio, 2 | 4 | 8) {
            return Err(format!(
                "unsupported PHOTON KV compression_ratio {}; expected 2, 4, or 8",
                self.compression_ratio
            )
            .into());
        }
        if self.main_kv_bytes_per_layer_page == 0 {
            return Err("main_kv_bytes_per_layer_page must be positive".into());
        }
        Ok(())
    }

    pub const fn total_layers(&self) -> usize {
        self.exact_layers + self.compressed_far_layers
    }

    pub const fn bytes_per_layer_page(&self) -> u64 {
        self.main_kv_bytes_per_layer_page + self.selector_bytes_per_layer_page
    }

    /// Stock uniform 1:1 bytes per 64-token page across all active layers (no PHOTON).
    pub const fn stock_page_bytes(&self) -> u64 {
        (self.total_layers() as u64) * self.bytes_per_layer_page()
    }

    /// Effective bytes per 64-token logical page under `self.mode`.
    ///
    /// Only `main_kv_bytes_per_layer_page` is scaled by `1 / compression_ratio`; the Level-1
    /// `compressed_k_cache` selector plane (`selector_bytes_per_layer_page`) is NEVER double-compressed.
    pub fn effective_page_bytes(&self) -> Result<u64> {
        self.validate()?;
        let base = self.stock_page_bytes();
        if self.mode == PhotonMode::Off {
            return Ok(base);
        }
        let bvh_overhead = (self.total_layers() as u64)
            .checked_mul(self.bvh_summary_bytes_per_layer_page)
            .ok_or("PHOTON BVH overhead byte overflow")?;
        let kv_savings = if self.mode.uses_hybrid_kv() && self.compressed_far_layers > 0 {
            let ratio = self.compression_ratio as u64;
            ((self.compressed_far_layers as u64)
                .checked_mul(self.main_kv_bytes_per_layer_page)
                .and_then(|v| v.checked_mul(ratio - 1))
                .ok_or("PHOTON KV savings byte overflow")?)
                / ratio
        } else {
            0
        };
        Ok(base.saturating_add(bvh_overhead).saturating_sub(kv_savings).max(1))
    }

    /// Per-active-request exact 1:1 Sink + Near ring bytes stored in `state_row_bytes`
    /// across `compressed_far_layers` (zero when HybridDiag KV compression is inactive).
    pub fn sink_near_ring_bytes_per_slot(
        &self,
        sink_tokens: usize,
        near_window: usize,
        page_tokens: usize,
    ) -> Result<u64> {
        self.validate()?;
        if page_tokens == 0 {
            return Err("page_tokens must be positive".into());
        }
        if !self.mode.uses_hybrid_kv() || self.compressed_far_layers == 0 {
            return Ok(0);
        }
        if !self.main_kv_bytes_per_layer_page.is_multiple_of(page_tokens as u64) {
            return Err("main_kv_bytes_per_layer_page must be divisible by page_tokens".into());
        }
        let bytes_per_token_layer = self.main_kv_bytes_per_layer_page / (page_tokens as u64);
        let ring_tokens = (sink_tokens as u64)
            .checked_add(near_window as u64)
            .ok_or("PHOTON sink+near token count overflow")?;
        ring_tokens
            .checked_mul(self.compressed_far_layers as u64)
            .and_then(|v| v.checked_mul(bytes_per_token_layer))
            .ok_or_else(|| "PHOTON sink+near ring byte overflow".into())
    }

    /// Ratio `stock_page_bytes / effective_page_bytes` (> 1.0 means higher live VRAM KV capacity).
    pub fn capacity_multiplier(&self) -> Result<f64> {
        let eff = self.effective_page_bytes()?;
        Ok(self.stock_page_bytes() as f64 / eff as f64)
    }

    /// Maximum live tokens fitting inside `vram_kv_budget_bytes` at `page_tokens` per page.
    pub fn max_live_tokens(&self, vram_kv_budget_bytes: u64, page_tokens: usize) -> Result<u64> {
        if page_tokens == 0 {
            return Err("page_tokens must be positive".into());
        }
        let eff = self.effective_page_bytes()?;
        Ok((vram_kv_budget_bytes / eff).saturating_mul(page_tokens as u64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::PrefixHistory;
    use std::collections::HashSet;

    #[test]
    fn photon_mode_core_parameter_validation_is_fail_closed() {
        assert_eq!(PhotonMode::from_core_parameter(0.0).unwrap(), PhotonMode::Off);
        assert_eq!(PhotonMode::from_core_parameter(-0.0).unwrap(), PhotonMode::Off);
        assert_eq!(PhotonMode::from_core_parameter(1.0).unwrap(), PhotonMode::Index);
        assert_eq!(PhotonMode::from_core_parameter(2.0).unwrap(), PhotonMode::HybridKv);
        assert_eq!(PhotonMode::from_core_parameter(3.0).unwrap(), PhotonMode::Full);

        assert!(PhotonMode::from_core_parameter(-1.0).is_err());
        assert!(PhotonMode::from_core_parameter(0.5).is_err());
        assert!(PhotonMode::from_core_parameter(4.0).is_err());
        assert!(PhotonMode::from_core_parameter(f32::NAN).is_err());
        assert!(PhotonMode::from_core_parameter(f32::INFINITY).is_err());
    }

    #[test]
    fn qwen4_tp2_unified_and_dedicated_page_budgets_match_python_recipe() {
        // Unified T=1+T=3 (preserve_t1_exact=true): 14 exact + 4 compressed p1 layers on TP2.
        // Each QSA layer page on TP2 = 32,768 B FP8 main_k+main_v + 4,096 B BF16 compressed_k_cache = 36,864 B.
        let unified_t3 = PhotonPageBudget {
            mode: PhotonMode::Full,
            exact_layers: 14,
            compressed_far_layers: 4,
            compression_ratio: 4,
            main_kv_bytes_per_layer_page: 32_768,
            selector_bytes_per_layer_page: 4_096,
            bvh_summary_bytes_per_layer_page: PHOTON_BVH_SUMMARY_BYTES_PER_PAGE,
        };
        assert_eq!(unified_t3.bytes_per_layer_page(), 36_864);
        assert_eq!(unified_t3.stock_page_bytes(), 18 * 36_864);
        assert_eq!(
            unified_t3.effective_page_bytes().unwrap(),
            18 * 36_864 + 18 * 780 - (4 * 32_768 * 3) / 4
        );
        assert!(unified_t3.capacity_multiplier().unwrap() > 1.14);
        // 4 compressed layers * 1,280 sink+near tokens * 512 B/tok = 2,621,440 B (2.5 MiB/slot).
        assert_eq!(
            unified_t3.sink_near_ring_bytes_per_slot(256, 1024, 64).unwrap(),
            2_621_440
        );

        // Dedicated T=3 / Elastic VMM far_page_tables pool: 10 exact + 8 compressed (p0+p1) layers.
        let dedicated_t3 = PhotonPageBudget {
            mode: PhotonMode::HybridKv,
            exact_layers: 10,
            compressed_far_layers: 8,
            compression_ratio: 4,
            main_kv_bytes_per_layer_page: 32_768,
            selector_bytes_per_layer_page: 4_096,
            bvh_summary_bytes_per_layer_page: PHOTON_BVH_SUMMARY_BYTES_PER_PAGE,
        };
        assert_eq!(
            dedicated_t3.effective_page_bytes().unwrap(),
            18 * 36_864 + 18 * 780 - (8 * 32_768 * 3) / 4
        );
        // 8 compressed layers * 1,280 sink+near tokens * 512 B/tok = 5,242,880 B (5.0 MiB/slot).
        assert_eq!(
            dedicated_t3.sink_near_ring_bytes_per_slot(256, 1024, 64).unwrap(),
            5_242_880
        );
        // 37.34 GiB QSA KV pool -> jumps from ~1.93M live tokens to ~2.66M live tokens (1.38x honest)!
        let vram_qsa_bytes = (37.34_f64 * 1024.0 * 1024.0 * 1024.0) as u64;
        let stock_toks = (vram_qsa_bytes / dedicated_t3.stock_page_bytes()) * 64;
        let photon_toks = dedicated_t3.max_live_tokens(vram_qsa_bytes, 64).unwrap();
        assert!(
            dedicated_t3.capacity_multiplier().unwrap() > 1.375,
            "expected >1.375x honest KV multiplier on 8/18 compressed looped visits"
        );
        assert!(photon_toks > (stock_toks * 137) / 100);
    }

    #[test]
    fn d03_prefix_isolation_and_optane_legacy_compatibility_across_eight_variants() {
        let id = [0xA5u8; 32];
        let prompt: Vec<u32> = (100..=355).collect();

        // All 8 unified variants:
        // - T=1 Photon variants bind PhotonMode::Index (1.0) since T=1 keeps all 10 QSA layers exact.
        // - T=3 Photon variants bind PhotonMode::Full (3.0).
        let configs = [
            ("", 0.0_f32, None, PhotonMode::Off),
            ("", 0.0_f32, None, PhotonMode::Index),
            ("", 1.0_f32, None, PhotonMode::Off),
            ("", 1.0_f32, None, PhotonMode::Index),
            ("t3", 0.0_f32, Some(0.0_f32), PhotonMode::Off),
            ("t3", 0.0_f32, Some(0.0_f32), PhotonMode::Full),
            ("t3", 1.0_f32, Some(0.0_f32), PhotonMode::Off),
            ("t3", 1.0_f32, Some(0.0_f32), PhotonMode::Full),
        ];

        let mut histories = Vec::with_capacity(configs.len());
        for (variant, steering, omega, mode) in configs {
            let mut params: Vec<(&str, f32)> = vec![
                ("steering_scale", steering),
                (PHOTON_MODE_PARAMETER, mode.as_f32()),
            ];
            if let Some(o) = omega {
                params.push(("loop_cd_omega", o));
            }
            let mut h = PrefixHistory::with_variant_and_core_parameters(id, variant, params);
            h.append(&prompt, &[]).unwrap();
            histories.push(h);
        }

        for pos in [0u64, 64, 128, 192, 256] {
            let unique: HashSet<[u8; 16]> = histories
                .iter()
                .map(|h| h.key_at(pos).unwrap().digest)
                .collect();
            assert_eq!(
                unique.len(),
                configs.len(),
                "D-03 prefix leak across unified WARMIND/Looped/PHOTON variants at pos={pos}"
            );
        }

        // F-12: Stock variants with photon_mode=Off (0.0 / -0.0) match pre-PHOTON (39ad4dd) Optane
        // root digests byte-for-byte when photon_mode is absent from core_parameters!
        let mut legacy_t1 =
            PrefixHistory::with_variant_and_core_parameters(id, "", [("steering_scale", 0.0)]);
        legacy_t1.append(&prompt, &[]).unwrap();
        assert_eq!(legacy_t1.key_at(0), histories[0].key_at(0));
        assert_eq!(legacy_t1.key_at(256), histories[0].key_at(256));

        let mut legacy_t3 = PrefixHistory::with_variant_and_core_parameters(
            id,
            "t3",
            [("steering_scale", 1.0), ("loop_cd_omega", 0.0)],
        );
        legacy_t3.append(&prompt, &[]).unwrap();
        assert_eq!(legacy_t3.key_at(0), histories[6].key_at(0));
        assert_eq!(legacy_t3.key_at(256), histories[6].key_at(256));

        // Canonical -0.0 == +0.0 on photon_mode=Off preserves exact stock cache reuse.
        let mut neg_zero = PrefixHistory::with_variant_and_core_parameters(
            id,
            "",
            [("steering_scale", -0.0), (PHOTON_MODE_PARAMETER, -0.0)],
        );
        neg_zero.append(&prompt, &[]).unwrap();
        assert_eq!(neg_zero.key_at(256), histories[0].key_at(256));
    }
}
