/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Area-budgeted resize, white-composited RGBA support, and interleaved RGB patch packing.

use super::*;

pub(super) fn hash_composited_rgb(pixels: &[u8], alpha: &[u8], hash: &mut sha2::Sha256) {
    use sha2::Digest;
    // Matches Pillow's Image.alpha_composite onto opaque white without a full-image heap copy.
    let mut chunk = [0u8; 3 * 512];
    let mut len = 0usize;
    for (rgb, &a) in pixels.chunks_exact(3).zip(alpha) {
        for &c in rgb {
            chunk[len] = super::resize::composite_sample(c, a);
            len += 1;
        }
        if len == chunk.len() {
            hash.update(chunk);
            len = 0;
        }
    }
    if len != 0 {
        hash.update(&chunk[..len]);
    }
}

#[cfg(test)]
pub(super) fn composite_alpha_rgb(pixels: &[u8], alpha: &[u8]) -> Vec<u8> {
    // Matches Pillow's Image.alpha_composite onto opaque white (255, 255, 255, 255)
    // as applied by Transformers on decoded RGBA inputs.
    let mut composited = Vec::with_capacity(pixels.len());
    for (rgb, &a) in pixels.chunks_exact(3).zip(alpha) {
        for &c in rgb {
            composited.push(super::resize::composite_sample(c, a));
        }
    }
    composited
}

#[derive(Clone)]
pub(super) struct Processor {
    limits: ImageLimits,
    patch_size: usize,
    pooling: usize,
    max_soft_tokens: usize,
    max_target_pixels: usize,
}

impl Processor {
    pub(super) fn load(settings: AreaBudgetImageSettings, limits: ImageLimits) -> Result<Self> {
        // Defensive wire caps prevent pathological patch/pooling allocations from malformed payloads.
        if settings.patch_size == 0 || settings.patch_size > 64 {
            return Err(format!(
                "area-budget patch_size ({}) must be in 1..=64",
                settings.patch_size
            )
            .into());
        }
        if settings.pooling_kernel_size == 0 || settings.pooling_kernel_size > 16 {
            return Err(format!(
                "area-budget pooling_kernel_size ({}) must be in 1..=16",
                settings.pooling_kernel_size
            )
            .into());
        }
        if settings.max_soft_tokens == 0 {
            return Err("area-budget max_soft_tokens must be positive".into());
        }
        settings
            .max_soft_tokens
            .checked_add(2)
            .ok_or("area-budget max_soft_tokens overflows")?;
        let pooling_area = settings
            .pooling_kernel_size
            .checked_mul(settings.pooling_kernel_size)
            .ok_or("area-budget pooling area overflow")?;
        if pooling_area != limits.patches_per_feature {
            return Err(format!(
                "area-budget pooling area ({}x{} = {pooling_area}) differs from prepared patches_per_feature ({})",
                settings.pooling_kernel_size,
                settings.pooling_kernel_size,
                limits.patches_per_feature
            )
            .into());
        }
        let max_patches = settings
            .max_soft_tokens
            .checked_mul(pooling_area)
            .ok_or("area-budget max patch budget overflow")?;
        if max_patches > limits.max_patches_per_image {
            return Err(format!(
                "area-budget max patch budget ({} * {pooling_area} = {max_patches}) exceeds prepared max_patches_per_image ({})",
                settings.max_soft_tokens, limits.max_patches_per_image
            )
            .into());
        }
        let max_target_pixels = max_patches
            .checked_mul(settings.patch_size * settings.patch_size)
            .ok_or("area-budget target pixel budget overflow")?;
        Ok(Self {
            limits,
            patch_size: settings.patch_size,
            pooling: settings.pooling_kernel_size,
            max_soft_tokens: settings.max_soft_tokens,
            max_target_pixels,
        })
    }

    pub(super) fn patch_features(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    pub(super) fn patches_per_feature(&self) -> usize {
        self.pooling * self.pooling
    }

    pub(super) fn max_soft_tokens(&self) -> usize {
        self.max_soft_tokens
    }

    fn side_multiple(&self) -> usize {
        self.patch_size * self.pooling
    }

    pub(super) fn geometry(&self, width: usize, height: usize) -> Result<ImageGeometry> {
        check_input_extent(self.limits, width, height)?;
        let side = self.side_multiple();
        let target_pixels = self.max_target_pixels as f64;
        let source_pixels = (width as f64) * (height as f64);
        let factor = (target_pixels / source_pixels).sqrt();
        let ideal_height = factor * height as f64;
        let ideal_width = factor * width as f64;
        let mut target_height = (ideal_height / side as f64).floor() as usize * side;
        let mut target_width = (ideal_width / side as f64).floor() as usize * side;
        if target_height == 0 && target_width == 0 {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image resizes below one area-budget patch group",
            ))));
        }
        if target_height == 0 {
            target_height = side;
            target_width = (width / height)
                .min(self.max_soft_tokens)
                .checked_mul(side)
                .ok_or_else(|| {
                    Error::frontend(FrontendError::Input(Failure::new(
                        "area-budget resize exceeds soft-token geometry",
                    )))
                })?;
        } else if target_width == 0 {
            target_width = side;
            target_height = (height / width)
                .min(self.max_soft_tokens)
                .checked_mul(side)
                .ok_or_else(|| {
                    Error::frontend(FrontendError::Input(Failure::new(
                        "area-budget resize exceeds soft-token geometry",
                    )))
                })?;
        }
        if target_height
            .checked_mul(target_width)
            .is_none_or(|pixels| pixels > self.max_target_pixels)
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "area-budget resize exceeds the soft-token budget",
            ))));
        }
        let grid_h = target_height / self.patch_size;
        let grid_w = target_width / self.patch_size;
        let patches = grid_h * grid_w;
        check_image_patches(self.limits, patches)?;
        const MAX_RESIZE_WORKING_BYTES: usize = 64 * 1024 * 1024;
        if super::resize::working_memory_bytes(width, height, target_width, target_height)
            .is_none_or(|bytes| bytes > MAX_RESIZE_WORKING_BYTES)
        {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "area-budget image resize exceeds working memory budget",
            ))));
        }
        Ok(ImageGeometry {
            height: target_height,
            width: target_width,
            grid_thw: [1, grid_h as i64, grid_w as i64],
            patches,
            tokens: patches / (self.pooling * self.pooling),
        })
    }

    pub(super) fn resized_rgb(&self, image: &RgbImage) -> Result<(ImageGeometry, Vec<u8>)> {
        let geometry = self.geometry(image.width, image.height)?;
        Ok((
            geometry,
            resize::resize_composited(image, geometry.width, geometry.height),
        ))
    }

    pub(super) fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        self.limits.check_batch(images.len(), 0)?;
        let geometry: Vec<_> = images
            .iter()
            .map(|image| self.geometry(image.width, image.height))
            .collect::<Result<_>>()?;
        let total: usize = geometry
            .iter()
            .try_fold(0usize, |sum, image| sum.checked_add(image.patches))
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new("patch count overflow")))
            })?;
        self.limits.check_batch(images.len(), total)?;
        let patch_features = self.patch_features();
        let mut result = ProcessedImages {
            geometry,
            cu_seqlens: vec![0],
            ..Default::default()
        };
        result.reserve_outputs(total, patch_features, false, images.len(), images.len() + 1)?;
        for (image, geometry) in images.iter().zip(&result.geometry) {
            let pixels = resize::resize_composited(image, geometry.width, geometry.height);
            let grid_h = geometry.height / self.patch_size;
            let grid_w = geometry.width / self.patch_size;
            // AreaBudget patch vectors interleave RGB per pixel: (y, x, channel).
            for row in 0..grid_h {
                for column in 0..grid_w {
                    result.position_ids.push([column as i64, row as i64]);
                    for y in 0..self.patch_size {
                        for x in 0..self.patch_size {
                            let offset = ((row * self.patch_size + y) * geometry.width
                                + column * self.patch_size
                                + x)
                                * 3;
                            for channel in 0..3 {
                                result
                                    .pixel_values
                                    .push(pixels[offset + channel] as f32 * (1.0 / 255.0));
                            }
                        }
                    }
                }
            }
            result
                .cu_seqlens
                .push(result.cu_seqlens.last().unwrap() + geometry.patches as i32);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::images::ImageSettings;
    use sha2::{Digest, Sha256};

    fn processor_with_budget(max_soft_tokens: usize) -> ImageProcessor {
        let max_patches = max_soft_tokens * 9;
        ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                patch_size: 16,
                pooling_kernel_size: 3,
                max_soft_tokens,
            }),
            ImageLimits {
                max_patches_per_image: max_patches,
                max_total_patches: max_patches * 4,
                patches_per_feature: 9,
                ..ImageLimits::default()
            },
        )
        .unwrap()
    }

    fn processor() -> ImageProcessor {
        processor_with_budget(280)
    }

    #[test]
    fn load_validates_pooling_patch_budget_and_overflow() {
        let settings = AreaBudgetImageSettings {
            patch_size: 16,
            pooling_kernel_size: 3,
            max_soft_tokens: 280,
        };
        let pooling_err = ImageProcessor::load(
            ImageSettings::AreaBudget(settings.clone()),
            ImageLimits {
                patches_per_feature: 4,
                max_patches_per_image: 2520,
                ..ImageLimits::default()
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            pooling_err.contains("patches_per_feature")
                && pooling_err.contains("9")
                && pooling_err.contains("4"),
            "{pooling_err}"
        );
        let budget_err = ImageProcessor::load(
            ImageSettings::AreaBudget(settings.clone()),
            ImageLimits {
                patches_per_feature: 9,
                max_patches_per_image: 2519,
                ..ImageLimits::default()
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            budget_err.contains("max_patches_per_image")
                && budget_err.contains("2520")
                && budget_err.contains("2519"),
            "{budget_err}"
        );
        let zero_err = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                max_soft_tokens: 0,
                ..settings.clone()
            }),
            ImageLimits {
                patches_per_feature: 9,
                max_patches_per_image: 2520,
                ..ImageLimits::default()
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert!(zero_err.contains("max_soft_tokens"), "{zero_err}");

        let overflow_err = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                max_soft_tokens: usize::MAX,
                ..settings
            }),
            ImageLimits {
                patches_per_feature: 9,
                max_patches_per_image: usize::MAX,
                max_total_patches: i32::MAX as usize,
                ..ImageLimits::default()
            },
        )
        .err()
        .unwrap()
        .to_string();
        assert!(overflow_err.contains("overflow"), "{overflow_err}");

        // Arbitrary encoder soft-token budgets beyond Gemma 4 presets load cleanly.
        for budget in [256usize, 512, 1024] {
            let proc = processor_with_budget(budget);
            let geom = proc.geometry(1920, 1080).unwrap();
            assert!(geom.tokens <= budget);
            assert_eq!(geom.patches, geom.tokens * 9);
        }
    }

    #[test]
    fn composite_alpha_rgb_matches_white_background_rounding() {
        let rgb = [10, 200, 127, 40, 80, 120, 15, 25, 35];
        let alpha = [0, 128, 255];
        let expected = [255, 255, 255, 147, 167, 187, 15, 25, 35];
        assert_eq!(composite_alpha_rgb(&rgb, &alpha), expected);

        let mut streaming = sha2::Sha256::new();
        hash_composited_rgb(&rgb, &alpha, &mut streaming);
        assert_eq!(
            format!("{:x}", streaming.finalize()),
            format!("{:x}", Sha256::digest(expected)),
        );
    }

    #[test]
    fn supported_soft_token_budgets_match_geometry_table() {
        let cases = [
            (70, (1600, 900), (528, 288), 594, 66),
            (70, (96, 96), (384, 384), 576, 64),
            (70, (3000, 300), (1248, 96), 468, 52),
            (140, (1600, 900), (720, 384), 1080, 120),
            (140, (96, 96), (528, 528), 1089, 121),
            (140, (3000, 300), (1776, 144), 999, 111),
            (280, (1600, 900), (1056, 576), 2376, 264),
            (280, (96, 96), (768, 768), 2304, 256),
            (280, (3000, 300), (2496, 240), 2340, 260),
            (560, (1600, 900), (1488, 816), 4743, 527),
            (560, (96, 96), (1104, 1104), 4761, 529),
            (560, (3000, 300), (3552, 336), 4662, 518),
        ];
        for (budget, (in_w, in_h), (out_w, out_h), patches, tokens) in cases {
            let proc = processor_with_budget(budget);
            let g = proc.geometry(in_w, in_h).unwrap();
            assert_eq!(
                (g.width, g.height, g.patches, g.tokens),
                (out_w, out_h, patches, tokens),
                "budget={budget} input=({in_w},{in_h})"
            );
        }
    }

    #[test]
    fn extreme_aspect_and_working_memory_guards() {
        let proc = processor();
        for (in_w, in_h) in [(1usize, 64 * 1024 * 1024), (64 * 1024 * 1024, 1usize)] {
            let err = proc.geometry(in_w, in_h).unwrap_err().to_string();
            assert!(err.contains("working memory"), "{in_w}x{in_h}: {err}");
        }

        // Large-patch config whose resized RGB output exceeds 64 MiB is rejected before allocation.
        let large_proc = ImageProcessor::load(
            ImageSettings::AreaBudget(AreaBudgetImageSettings {
                patch_size: 64,
                pooling_kernel_size: 4,
                max_soft_tokens: 1120,
            }),
            ImageLimits {
                max_input_pixels: 100_000_000,
                max_patches_per_image: 17_920,
                max_total_patches: 17_920,
                patches_per_feature: 16,
                ..ImageLimits::default()
            },
        )
        .unwrap();
        let err = large_proc.geometry(8_000, 8_000).unwrap_err().to_string();
        assert!(err.contains("working memory"), "{err}");
    }

    #[test]
    fn canonical_processor_pixels_positions_and_resize() {
        use serde_json::{Value, json};
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../tests/frontend/gemma4_images.json"))
                .unwrap();
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        for case in fixture["cases"].as_array().unwrap() {
            let width = case["width"].as_u64().unwrap() as usize;
            let height = case["height"].as_u64().unwrap() as usize;
            let seed = case["seed"].as_u64().unwrap() as usize;
            let max_soft_tokens = case["max_soft_tokens"].as_u64().unwrap() as usize;
            let processor = processor_with_budget(max_soft_tokens);
            let pixels: Vec<u8> = (0..height)
                .flat_map(|y| {
                    (0..width).flat_map(move |x| {
                        [(x * 7 + seed * 31) as u8, (y * 11) as u8, (x + y * 3) as u8]
                    })
                })
                .collect();
            let image = RgbImage::new(width, height, pixels).unwrap();
            let (geometry, resized) = processor.resized_rgb(&image).unwrap();
            assert_eq!(
                json!(geometry.grid_thw),
                case["grid"],
                "{width}x{height}@{max_soft_tokens}"
            );
            assert_eq!(
                geometry.tokens as u64,
                case["tokens"].as_u64().unwrap(),
                "{width}x{height}@{max_soft_tokens}"
            );
            assert_eq!(
                geometry.patches as u64,
                case["patches"].as_u64().unwrap(),
                "{width}x{height}@{max_soft_tokens}"
            );
            assert_eq!(
                hash(&resized),
                case["resized"],
                "resize {width}x{height}@{max_soft_tokens}"
            );
            let processed = processor.process(&[image]).unwrap();
            let pixels: Vec<u8> = processed
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash(&pixels),
                case["pixels"],
                "pixels {width}x{height}@{max_soft_tokens}"
            );
            let positions: Vec<u8> = processed
                .position_ids
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash(&positions),
                case["positions"],
                "positions {width}x{height}@{max_soft_tokens}"
            );
            assert_eq!(processed.cu_seqlens, [0, geometry.patches as i32]);
            assert!(processed.interpolation_indices.is_empty());
        }
    }

    #[test]
    fn encoded_rgba_pngs_composite_onto_white_and_distinguish_semantic_identity() {
        use super::super::ImageEncoding;
        use serde_json::{Value, json};
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../tests/frontend/gemma4_images.json"))
                .unwrap();
        let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let hex_decode = |hex: &str| -> Vec<u8> {
            hex.as_bytes()
                .chunks_exact(2)
                .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
                .collect()
        };
        let encoded_cases = fixture["encoded_cases"].as_array().unwrap();
        assert_eq!(encoded_cases.len(), 2);
        for case in encoded_cases {
            let name = case["name"].as_str().unwrap();
            let max_soft_tokens = case["max_soft_tokens"].as_u64().unwrap() as usize;
            let proc = processor_with_budget(max_soft_tokens);
            let encoded = hex_decode(case["png_hex"].as_str().unwrap());
            let decoded = proc.decode_encoded(ImageEncoding::Png, &encoded).unwrap();
            assert!(decoded.alpha.is_some(), "{name} should retain alpha");

            let (geometry, resized) = proc.resized_rgb(&decoded).unwrap();
            assert_eq!(json!(geometry.grid_thw), case["grid"], "{name} grid");
            assert_eq!(
                geometry.tokens as u64,
                case["tokens"].as_u64().unwrap(),
                "{name} tokens"
            );
            assert_eq!(
                geometry.patches as u64,
                case["patches"].as_u64().unwrap(),
                "{name} patches"
            );
            assert_eq!(hash(&resized), case["resized"].as_str().unwrap(), "{name} resize");

            let processed = proc.process(&[decoded.clone()]).unwrap();
            let pixel_bytes: Vec<u8> = processed
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash(&pixel_bytes),
                case["pixels"].as_str().unwrap(),
                "{name} pixels"
            );

            // Stripping alpha vs retaining alpha alters semantic_identity, while pre-composited RGB matches.
            let stripped =
                RgbImage::new(decoded.width, decoded.height, decoded.pixels.clone()).unwrap();
            assert_ne!(
                proc.semantic_identity(&decoded),
                proc.semantic_identity(&stripped),
                "{name} stripped alpha must not collide in prefix cache"
            );
            let composited = RgbImage::new(
                decoded.width,
                decoded.height,
                composite_alpha_rgb(&decoded.pixels, decoded.alpha.as_deref().unwrap()),
            )
            .unwrap();
            assert_eq!(
                proc.semantic_identity(&decoded),
                proc.semantic_identity(&composited),
                "{name} pre-composited RGB should match composited RGBA identity"
            );
            // Ordinary 24 MP RGBA images admit cleanly because compositing streams without a full copy.
            let megapixel_24 = proc.geometry(6_000, 4_000).unwrap();
            assert!(
                resize::working_memory_bytes(6_000, 4_000, megapixel_24.width, megapixel_24.height)
                    .unwrap()
                    < 64 * 1024 * 1024
            );
        }
    }

    #[test]
    fn geometry_matches_the_hugging_face_processor() {
        let processor = processor();
        for (width, height, grid, tokens) in [
            (1, 1, [1, 48, 48], 256),
            (672, 672, [1, 48, 48], 256),
            (1008, 672, [1, 39, 60], 260),
            (91, 37, [1, 30, 78], 260),
            (1920, 1080, [1, 36, 66], 264),
            (100, 3000, [1, 273, 9], 273),
            (3000, 100, [1, 9, 273], 273),
            (10, 3000, [1, 840, 3], 280),
            (3000, 10, [1, 3, 840], 280),
        ] {
            let geometry = processor.geometry(width, height).unwrap();
            assert_eq!(geometry.grid_thw, grid, "{width}x{height}");
            assert_eq!(geometry.tokens, tokens, "{width}x{height}");
            assert_eq!(geometry.tokens * 9, geometry.patches, "{width}x{height}");
        }
    }

    #[test]
    fn pixels_interleave_rgb_and_positions_are_xy() {
        let processor = processor();
        let pixels: Vec<u8> = (0..37 * 91 * 3).map(|x| (x % 256) as u8).collect();
        let image = RgbImage::new(91, 37, pixels).unwrap();
        let processed = processor.process(&[image]).unwrap();
        let geometry = processed.geometry[0];
        assert_eq!(geometry.grid_thw, [1, 30, 78]);
        assert_eq!(processed.pixel_values.len(), geometry.patches * 3 * 16 * 16);
        assert_eq!(processed.position_ids[0], [0, 0]);
        assert_eq!(processed.position_ids[1], [1, 0]);
        assert_eq!(
            processed.position_ids[geometry.grid_thw[2] as usize],
            [0, 1]
        );
        assert_eq!(processed.cu_seqlens, [0, geometry.patches as i32]);
    }

    #[cfg(feature = "server")]
    #[test]
    #[ignore = "requires FLARE_GEMMA4_TEST_SNAPSHOT"]
    fn checkpoint_tokens_expand_the_image_envelope() {
        use crate::frontend::{Asset, FrontendAssets};
        use std::path::PathBuf;
        let snapshot = PathBuf::from(
            std::env::var_os("FLARE_GEMMA4_TEST_SNAPSHOT")
                .expect("FLARE_GEMMA4_TEST_SNAPSHOT must be set"),
        );
        assert!(
            snapshot.join("tokenizer.json").is_file(),
            "missing tokenizer.json under {}",
            snapshot.display()
        );
        let asset = |name: &str| {
            let path = snapshot.join(name);
            Asset {
                sha256: format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
                path,
                range: None,
            }
        };
        // Frontend::load requires a chat template asset for PromptEncoder::Jinja (frontend/mod.rs).
        struct TempFile(PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let template = TempFile(
            std::env::temp_dir().join(format!("gemma4-template-{}.jinja", std::process::id())),
        );
        let template_bytes = b"{% mark %}{{ messages[0].content }}";
        std::fs::write(&template.0, template_bytes).unwrap();
        let chat_template = Asset {
            sha256: format!("{:x}", Sha256::digest(template_bytes)),
            path: template.0.clone(),
            range: None,
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("tokenizer.json"),
                tokens: crate::frontend::test_support::tokens(&asset("tokenizer_config.json"))
                    .unwrap(),
                chat_template: Some(chat_template),
            },
            Default::default(),
        )
        .unwrap();
        drop(template);
        let processor = processor();
        let image = processor
            .describe_image(&RgbImage::new(91, 37, vec![128; 91 * 37 * 3]).unwrap())
            .unwrap();
        let boi = frontend.encode("<|image>", false).unwrap()[0];
        let feature_token = frontend.encode("<|image|>", false).unwrap()[0];
        let eoi = frontend.encode("<image|>", false).unwrap()[0];
        let rendered = crate::frontend::RenderedPrompt {
            text: "Look <|image|> now".into(),
            token_ids: frontend.encode("Look <|image|> now", false).unwrap(),
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
            untrusted_token_spans: vec![],
            untrusted_image_indices: vec![],
        };
        let image_tokens = crate::model::contract::ImageTokenLayout {
            feature_token,
            span: Some(crate::model::contract::ImageSpan {
                start_token: boi,
                end_token: eoi,
                max_tokens: 282,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
        };
        let prepared = super::super::layouts::bracketed::prepare_input(
            &frontend,
            Some(&processor),
            &rendered,
            &[image],
            Some(&image_tokens),
        )
        .unwrap();
        assert_eq!(prepared.data.spans.len(), 1);
        let span = &prepared.data.spans[0];
        assert_eq!(span.len(), 262);
        assert_eq!(prepared.tokens[span.start], boi);
        assert_eq!(prepared.tokens[span.end - 1], eoi);
        assert!(
            prepared.tokens[span.start + 1..span.end - 1]
                .iter()
                .all(|id| *id == feature_token)
        );
        assert_eq!(prepared.data.vision_token_indices[span.start], -1);
        assert_eq!(prepared.data.vision_token_indices[span.end - 1], -1);
        assert_eq!(
            prepared.data.vision_token_indices[span.start + 1..span.end - 1],
            (0..260).collect::<Vec<_>>()
        );
    }
}
