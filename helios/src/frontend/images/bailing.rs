/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bailing (`bailing_moe_v3_vl` / Ling-3.3-flash) image preprocessing, bilinear position
//! interpolation, and centered 3D MRoPE prompt expansion.

use super::*;

#[derive(Clone)]
pub(super) struct BailingProcessor {
    pub(super) patches: patches::PatchProcessor,
    pub(super) position_side: usize,
    pub(super) image_token_id: u32,
    pub(super) video_token_id: u32,
}

impl BailingProcessor {
    pub(super) fn load(settings: &BailingImageSettings, limits: ImageLimits) -> Result<Self> {
        if settings.min_pixels == 0
            || settings.max_pixels < settings.min_pixels
            || settings.position_side != 48
            || settings.image_token_id == settings.video_token_id
            || settings.image_mean.iter().any(|v| !v.is_finite())
            || settings
                .image_std
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err("invalid prepared Bailing image settings".into());
        }
        Ok(Self {
            patches: patches::PatchProcessor {
                limits,
                patch_size: PATCH,
                min_pixels: settings.min_pixels,
                max_pixels: settings.max_pixels,
                normalization: patches::Normalization::Channel {
                    mean: settings.image_mean,
                    std: settings.image_std,
                },
                resize: resize::pillow,
            },
            position_side: settings.position_side,
            image_token_id: settings.image_token_id,
            video_token_id: settings.video_token_id,
        })
    }

    pub fn process(&self, images: &[RgbImage]) -> Result<ProcessedImages> {
        let mut result = self.patches.process(images)?;
        let side = self.position_side;
        let mut start = 0;
        result
            .interpolation_indices
            .reserve_exact(result.position_ids.len());
        result
            .interpolation_weights
            .reserve_exact(result.position_ids.len());
        for geometry in &result.geometry {
            let grid_h = geometry.height / PATCH;
            let grid_w = geometry.width / PATCH;
            for &[row, col] in &result.position_ids[start..start + geometry.patches] {
                let (h_floor, h_ceil, dh) = interpolation_coord(row as usize, grid_h, side);
                let (w_floor, w_ceil, dw) = interpolation_coord(col as usize, grid_w, side);
                let w11 = dh * dw;
                let w10 = dh - w11;
                let w01 = dw - w11;
                let w00 = 1.0 - dh - w01;
                result.interpolation_indices.push([
                    (h_floor * side + w_floor) as i64,
                    (h_floor * side + w_ceil) as i64,
                    (h_ceil * side + w_floor) as i64,
                    (h_ceil * side + w_ceil) as i64,
                ]);
                result.interpolation_weights.push([w00, w01, w10, w11]);
            }
            start += geometry.patches;
        }
        Ok(result)
    }

    /// Expands `<|image_pad|>` placeholders in rendered prompt tokens and computes centered
    /// 3D MRoPE positions matching `BailingMoeV3VLModel.get_rope_index`.
    pub fn expand_prompt(
        &self,
        frontend: &Frontend,
        prompt_token_ids: &[u32],
        images: &ProcessedImages,
    ) -> Result<ImagePrompt> {
        if frontend.encode(IMAGE_TOKEN, false)? != [self.image_token_id] {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image token ID does not match tokenizer",
            ))));
        }
        let placeholder_count = prompt_token_ids
            .iter()
            .filter(|id| **id == self.image_token_id)
            .count();
        if placeholder_count != images.geometry.len() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "image placeholder count does not match prepared images",
            ))));
        }
        if prompt_token_ids.contains(&self.video_token_id) {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "video inputs are not supported by the image processor",
            ))));
        }
        let total_tokens = images
            .geometry
            .iter()
            .try_fold(prompt_token_ids.len() - placeholder_count, |acc, g| {
                acc.checked_add(g.tokens)
            })
            .ok_or_else(|| {
                Error::frontend(FrontendError::Input(Failure::new(
                    "expanded prompt token count overflow",
                )))
            })?;
        let mut token_ids = Vec::with_capacity(total_tokens);
        let mut mm_token_type_ids = Vec::with_capacity(total_tokens);
        let mut positions: [Vec<i64>; 4] =
            std::array::from_fn(|_| Vec::with_capacity(total_tokens));
        let mut geometry_iter = images.geometry.iter();
        let mut current = 0i64;
        for &id in prompt_token_ids {
            if id == self.image_token_id {
                let geometry = geometry_iter.next().expect("placeholder count was checked");
                if geometry.grid_thw[0] != 1
                    || geometry.grid_thw[1] <= 0
                    || geometry.grid_thw[2] <= 0
                    || geometry.grid_thw[1] % MERGE as i64 != 0
                    || geometry.grid_thw[2] % MERGE as i64 != 0
                {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "invalid Bailing image grid geometry",
                    ))));
                }
                let height = geometry.grid_thw[1] / MERGE as i64;
                let width = geometry.grid_thw[2] / MERGE as i64;
                if usize::try_from(height)
                    .ok()
                    .and_then(|h| usize::try_from(width).ok().and_then(|w| h.checked_mul(w)))
                    != Some(geometry.tokens)
                {
                    return Err(Error::frontend(FrontendError::Input(Failure::new(
                        "image token group does not match image grid",
                    ))));
                }
                let h_offset = (height - 1) / 2;
                let w_offset = (width - 1) / 2;
                for y in 0..height {
                    for x in 0..width {
                        token_ids.push(self.image_token_id);
                        mm_token_type_ids.push(1);
                        positions[1].push(current);
                        positions[2].push(y - h_offset + current);
                        positions[3].push(x - w_offset + current);
                    }
                }
                // With llm_grid_t == 1, t_max + 1 == current + 1.
                current += 1;
            } else {
                token_ids.push(id);
                mm_token_type_ids.push(0);
                positions[1].push(current);
                positions[2].push(current);
                positions[3].push(current);
                current += 1;
            }
        }
        if geometry_iter.next().is_some() {
            return Err(Error::frontend(FrontendError::Input(Failure::new(
                "prepared image was not consumed by prompt",
            ))));
        }
        positions[0].extend((0..token_ids.len()).map(|index| index as i64));
        Ok(ImagePrompt {
            rope_delta: current - token_ids.len() as i64,
            token_ids,
            mm_token_type_ids,
            position_ids: positions,
        })
    }
}

/// Mirrors `torch.linspace(0, side - 1, size, dtype=torch.float32)` and returns
/// `(floor, ceil, delta)` for bilinear interpolation in `fast_pos_embed_interpolate`.
fn interpolation_coord(index: usize, size: usize, side: usize) -> (usize, usize, f32) {
    let source = if size <= 1 {
        0.0f32
    } else {
        let step = (side - 1) as f64 / (size - 1) as f64;
        if index < size / 2 {
            (index as f64 * step) as f32
        } else {
            ((side - 1) as f64 - (size - 1 - index) as f64 * step) as f32
        }
    };
    let floor = source.floor() as usize;
    let ceil = (floor + 1).min(side - 1);
    (floor, ceil, source - floor as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{Asset, FrontendAssets};
    use serde_json::Map;
    use sha2::{Digest, Sha256};

    const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
    const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

    fn bailing_settings(image_token_id: u32, video_token_id: u32) -> ImageSettings {
        ImageSettings::Bailing(BailingImageSettings {
            min_pixels: 4096,
            max_pixels: 4_194_304,
            position_side: 48,
            image_token_id,
            video_token_id,
            image_mean: CLIP_MEAN,
            image_std: CLIP_STD,
        })
    }

    fn bailing_frontend() -> (Frontend, u32, u32, u32, u32) {
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-bailing-img-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                [
                    "<|image_pad|>",
                    "<|video_pad|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                ]
                .map(|t| tokenizers::AddedToken::from(t, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    b"{% mark %}{{ messages[0].content }}",
                )),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(&root).unwrap();
        let img = frontend.encode("<|image_pad|>", false).unwrap()[0];
        let vid = frontend.encode("<|video_pad|>", false).unwrap()[0];
        let vs = frontend.encode("<|vision_start|>", false).unwrap()[0];
        let ve = frontend.encode("<|vision_end|>", false).unwrap()[0];
        (frontend, img, vid, vs, ve)
    }

    #[test]
    fn settings_validation_rejects_invalid_fields() {
        let base = BailingImageSettings {
            min_pixels: 4096,
            max_pixels: 4_194_304,
            position_side: 48,
            image_token_id: 157157,
            video_token_id: 156909,
            image_mean: CLIP_MEAN,
            image_std: CLIP_STD,
        };
        assert!(ImageProcessor::load(ImageSettings::Bailing(base.clone()), ImageLimits::default()).is_ok());
        for bad in [
            BailingImageSettings { min_pixels: 0, ..base.clone() },
            BailingImageSettings { max_pixels: 2048, ..base.clone() },
            BailingImageSettings { position_side: 32, ..base.clone() },
            BailingImageSettings { video_token_id: base.image_token_id, ..base.clone() },
            BailingImageSettings { image_mean: [f32::NAN, 0.5, 0.5], ..base.clone() },
            BailingImageSettings { image_std: [0.0, 0.5, 0.5], ..base.clone() },
            BailingImageSettings { image_std: [-0.1, 0.5, 0.5], ..base.clone() },
        ] {
            assert!(
                ImageProcessor::load(ImageSettings::Bailing(bad), ImageLimits::default()).is_err()
            );
        }
    }

    #[test]
    fn clip_pixels_pillow_resize_and_pos_embed_interpolation_match_reference() {
        let processor = ImageProcessor::load(
            bailing_settings(157157, 156909),
            ImageLimits {
                max_patches_per_image: 16_384,
                max_total_patches: 16_384,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();

        // Case 1: 96x64 exact grid (1, 4, 6), 24 patches, 6 merged tokens.
        let (w, h) = (96usize, 64usize);
        let pixels: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    [
                        ((x * 7 + y * 3) % 256) as u8,
                        ((y * 11 + x) % 256) as u8,
                        ((x * 5 + y * 13) % 256) as u8,
                    ]
                })
            })
            .collect();
        let img = RgbImage::new(w, h, pixels).unwrap();
        let processed = processor.process(&[img]).unwrap();
        assert_eq!(processed.geometry[0].grid_thw, [1, 4, 6]);
        assert_eq!(processed.geometry[0].patches, 24);
        assert_eq!(processed.geometry[0].tokens, 6);
        assert_eq!(processed.pixel_values.len(), 24 * 1536);
        assert_eq!(processed.cu_seqlens, vec![0, 24]);

        // Cross-checked against BailingMM2ImageProcessor + PyTorch fast_pos_embed_interpolate.
        let expected_r = [
            -1.7922626f32, -1.6900735, -1.5878845, -1.4856956, -1.3835065, -1.2813176,
        ];
        for (a, b) in processed.pixel_values[..6].iter().zip(expected_r) {
            assert!((a - b).abs() < 1e-6, "R mismatch: {a} vs {b}");
        }
        let expected_g = [-1.7520971f32, -1.7370893, -1.7220815];
        for (a, b) in processed.pixel_values[512..515].iter().zip(expected_g) {
            assert!((a - b).abs() < 1e-6, "G mismatch: {a} vs {b}");
        }
        let expected_b = [-1.4802198f32, -1.4091195, -1.3380191];
        for (a, b) in processed.pixel_values[1024..1027].iter().zip(expected_b) {
            assert!((a - b).abs() < 1e-6, "B mismatch: {a} vs {b}");
        }
        // Temporal patch duplication: t=0 (0..256) == t=1 (256..512) within channel 0.
        assert_eq!(
            &processed.pixel_values[0..256],
            &processed.pixel_values[256..512]
        );
        assert_eq!(
            &processed.interpolation_indices[..4],
            &[
                [0, 1, 48, 49],
                [9, 10, 57, 58],
                [720, 721, 768, 769],
                [729, 730, 777, 778],
            ]
        );
        let expected_wts = [
            [1.0f32, 0.0, 0.0, 0.0],
            [0.6000004, 0.39999962, 0.0, 0.0],
            [0.33333302, 0.0, 0.666667, 0.0],
            [0.19999993, 0.13333309, 0.40000045, 0.26666653],
        ];
        for (got, exp) in processed.interpolation_weights[..4]
            .iter()
            .zip(expected_wts)
        {
            for (g, e) in got.iter().zip(exp) {
                assert!((g - e).abs() < 1e-6, "weight mismatch: {g} vs {e}");
            }
        }

        // Case 2: 73x111 resized by Pillow bicubic -> smart_resize(111, 73) -> 96x64 -> grid (1, 6, 4).
        let (w2, h2) = (73usize, 111usize);
        let pixels2: Vec<u8> = (0..h2)
            .flat_map(|y| {
                (0..w2).flat_map(move |x| {
                    [
                        ((x * 13 + y * 5) % 256) as u8,
                        ((y * 7 + 19) % 256) as u8,
                        ((x * 3 + y * 17) % 256) as u8,
                    ]
                })
            })
            .collect();
        let img2 = RgbImage::new(w2, h2, pixels2).unwrap();
        let (geom2, resized2) = processor.resized_rgb(&img2).unwrap();
        assert_eq!(geom2.grid_thw, [1, 6, 4]);
        assert_eq!(
            format!("{:x}", Sha256::digest(&resized2)),
            "70d001d7cabf0f93931b34c8b78658401add7b83022ebfa6b55df15123e71242"
        );
        let proc2 = processor.process(&[img2]).unwrap();
        let pv2_bytes: Vec<u8> = proc2
            .pixel_values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            format!("{:x}", Sha256::digest(&pv2_bytes)),
            "cb6f457bcd20914706f685c6fd676de1b45cf7a82da057f92a57a5d5ccefd940"
        );
    }

    #[test]
    fn centered_3d_mrope_positions_match_modeling_bailing_moe_v3_3() {
        let (frontend, img_id, vid_id, vs_id, ve_id) = bailing_frontend();
        let processor = ImageProcessor::load(
            bailing_settings(img_id, vid_id),
            ImageLimits {
                max_patches_per_image: 16_384,
                max_total_patches: 16_384,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();

        // Image 1: 128x192 -> grid (1, 12, 8) -> llm 6x4 = 24 tokens (centered h goes to -1 when t=1).
        // Image 2: 96x64  -> grid (1, 4, 6)  -> llm 2x3 = 6 tokens.
        let img1 = RgbImage::new(128, 192, vec![128; 128 * 192 * 3]).unwrap();
        let img2 = RgbImage::new(96, 64, vec![64; 96 * 64 * 3]).unwrap();
        let processed = processor.process(&[img1, img2]).unwrap();
        assert_eq!(processed.geometry[0].grid_thw, [1, 12, 8]);
        assert_eq!(processed.geometry[1].grid_thw, [1, 4, 6]);

        let prompt_tokens = vec![vs_id, img_id, ve_id, 20, 21, vs_id, img_id, ve_id, 30];
        let expanded = processor
            .expand_prompt(&frontend, &prompt_tokens, &processed)
            .unwrap();
        assert_eq!(expanded.token_ids.len(), 37);
        assert_eq!(expanded.rope_delta, -28);
        assert_eq!(
            expanded.position_ids[0],
            (0..37i64).collect::<Vec<_>>()
        );
        assert_eq!(
            expanded.position_ids[1],
            vec![
                0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3,
                4, 5, 6, 6, 6, 6, 6, 6, 7, 8
            ]
        );
        assert_eq!(
            expanded.position_ids[2],
            vec![
                0, -1, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 2,
                3, 4, 5, 6, 6, 6, 7, 7, 7, 7, 8
            ]
        );
        assert_eq!(
            expanded.position_ids[3],
            vec![
                0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 2, 3,
                4, 5, 5, 6, 7, 5, 6, 7, 7, 8
            ]
        );

        // Video placeholder must be rejected cleanly with FrontendError::Input.
        let video_err = processor
            .expand_prompt(&frontend, &[vs_id, img_id, ve_id, vid_id], &processor.process(&[RgbImage::new(64, 64, vec![0; 64 * 64 * 3]).unwrap()]).unwrap())
            .err()
            .unwrap();
        assert!(matches!(video_err, Error::Frontend(FrontendError::Input(_))));
        assert_eq!(
            video_err.to_string(),
            "video inputs are not supported by the image processor"
        );
    }

    #[test]
    fn annotated_ling33_template_compiles_and_matches_bailingmm2_expand_and_mrope() {
        use serde_json::json;

        // Ling-3.3-flash chat_template.jinja annotated with `{%- mark -%}` after each
        // `<|role_end|>` and `\n` after `<|vision_end|>` (matching `BailingMM2Processor._expand_image_tokens`).
        const ANNOTATED_TEMPLATE: &str = r##"{#- Bailing V3 unified chat template (annotated for Helios message boundaries and _expand_image_tokens newline) -#}
{%- if enable_thinking is not defined %}
    {%- set enable_thinking = true %}
{%- endif %}
{%- if enable_thinking %}
    {%- set thinking_instruction = 'detailed thinking on' %}
{%- else %}
    {%- set thinking_instruction = 'detailed thinking off' %}
{%- endif %}
{%- if preserve_thinking is not defined %}
    {%- set preserve_thinking = true %}
{%- endif %}
{%- set image_count = namespace(value=0) %}
{%- set video_count = namespace(value=0) %}
{%- macro render_content(content, do_vision_count, is_system_content=false) %}
    {%- if content is string %}
        {{- content }}
    {%- elif content is iterable and content is not mapping %}
        {%- for item in content %}
            {%- set item_type = item.type if item.type is defined else '' %}
            {%- if item_type == 'image' or (not item_type and ('image' in item or 'image_url' in item)) %}
                {%- if do_vision_count %}
                    {%- set image_count.value = image_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Picture ' ~ image_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|vision_start|><|image_pad|><|vision_end|>\n' }}
            {%- elif item_type == 'video' or (not item_type and 'video' in item) %}
                {%- if do_vision_count %}
                    {%- set video_count.value = video_count.value + 1 %}
                {%- endif %}
                {%- if add_vision_id is defined and add_vision_id %}
                    {{- 'Video ' ~ video_count.value ~ ': ' }}
                {%- endif %}
                {{- '<|video_start|><|video_pad|><|video_end|>' }}
            {%- elif item_type == 'text' or (not item_type and 'text' in item) %}
                {{- item.text }}
            {%- else %}
                {{- raise_exception('Unexpected item type in content list: each item must have type image/video/text.') }}
            {%- endif %}
        {%- endfor %}
    {%- elif content is none or content is undefined %}
        {{- '' }}
    {%- else %}
        {{- raise_exception('Unexpected content type: expected string, list, or none.') }}
    {%- endif %}
{%- endmacro %}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{{- '<role>SYSTEM</role>' }}
{%- set has_thinking_instruction = false %}
{%- if messages[0].role == 'system' %}
    {%- set system_content = render_content(messages[0].content, false, true) %}
    {%- if 'detailed thinking on' in system_content or 'detailed thinking off' in system_content %}
        {%- set has_thinking_instruction = true %}
    {%- endif %}
    {{- system_content }}
    {%- if (tools or not has_thinking_instruction) and system_content and system_content[-1] != '\n' %}
        {{- '\n' }}
    {%- endif %}
{%- endif %}
{%- if tools %}
    {{- "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
    {%- for tool in tools %}
        {{- "\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n" }}
{%- endif %}
{%- if not has_thinking_instruction %}
    {{- thinking_instruction }}
{%- endif %}
{{- '<|role_end|>' }}{%- mark -%}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set user_content = render_content(message.content, false) %}
        {%- if not(user_content.startswith('<tool_response>') and user_content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- set tool_batch = namespace(start=0, contents=[]) %}
{%- for message in messages %}
    {%- if message.role == "user" %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>HUMAN</role>' + content + '<|role_end|>' }}{%- mark -%}
    {%- elif message.role == "system" %}
        {%- if not loop.first %}
            {%- set content = render_content(message.content, true, true) %}
            {{- '<role>SYSTEM</role>' + content + '<|role_end|>' }}{%- mark -%}
        {%- endif %}
    {%- elif message.role == "assistant" %}
        {%- set content = render_content(message.content, true) %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string and message.reasoning_content != '' %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- set content = content.rstrip('\n') if message.tool_calls else content %}
        {%- if preserve_thinking or loop.index0 > ns.last_query_index %}
            {%- if reasoning_content != '' %}
                {{- '<role>ASSISTANT</role>' + '\n<think>' + reasoning_content.strip('\n') + '</think>' + content.lstrip('\n') }}
            {%- else %}
                {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
            {%- endif %}
        {%- else %}
            {{- '<role>ASSISTANT</role>\n<think></think>' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- set tc = tool_call %}
                {%- if tool_call.function %}
                    {%- set tc = tool_call.function %}
                {%- endif %}
                {{- '<tool_call>' + tc.name }}
                {%- set _args = tc.arguments %}
                {%- for k, v in _args.items() %}
                    {{- '\n<arg_key>' + k + '</arg_key>' }}
                    {{- '\n<arg_value>' }}
                    {%- if v is string %}
                        {{- v }}
                    {%- else %}
                        {{- v | tojson(ensure_ascii=False) }}
                    {%- endif %}
                    {{- '</arg_value>' }}
                {%- endfor %}
                {{- '\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|role_end|>' }}{%- mark -%}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {%- set tool_batch.start = loop.index0 %}
            {%- set tool_batch.contents = [] %}
            {{- '<role>OBSERVATION</role>' }}
        {%- endif %}
        {%- set content = render_content(message.content, true) %}
        {%- set tool_batch.contents = tool_batch.contents + [content] %}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {%- set responses = tool_batch.contents %}
            {%- set previous = messages[tool_batch.start - 1] if tool_batch.start > 0 else none %}
            {%- if responses|length > 1 and previous and previous.role == "assistant" and previous.tool_calls %}
                {%- set call_ids = previous.tool_calls | map(attribute='id', default='') | list %}
                {%- set result_ids = messages[tool_batch.start:loop.index] | map(attribute='tool_call_id', default='') | list %}
                {%- if call_ids|length == result_ids|length and call_ids != result_ids %}
                    {%- set ordered = namespace(contents=[], valid=true) %}
                    {%- for call_id in call_ids %}
                        {%- if (call_id is not integer and (call_id is not string or not call_id))
                            or call_ids.count(call_id) != 1 or result_ids.count(call_id) != 1 %}
                            {%- set ordered.valid = false %}
                        {%- else %}
                            {%- set result_index = result_ids.index(call_id) %}
                            {%- set result_id = result_ids[result_index] %}
                            {%- set response = responses[result_index] %}
                            {%- if (result_id is not string and result_id is not integer)
                                or '<|image_pad|>' in response or '<|video_pad|>' in response %}
                                {%- set ordered.valid = false %}
                            {%- endif %}
                            {%- set ordered.contents = ordered.contents + [response] %}
                        {%- endif %}
                    {%- endfor %}
                    {%- if ordered.valid %}
                        {%- set responses = ordered.contents %}
                    {%- endif %}
                {%- endif %}
            {%- endif %}
            {%- for response in responses %}
                {{- '\n<tool_response>\n' }}
                {{- response }}
                {{- '\n</tool_response>' }}
            {%- endfor %}
            {{- '<|role_end|>' }}{%- mark -%}
        {%- endif %}
    {%- else %}
        {%- set content = render_content(message.content, true) %}
        {{- '<role>' + message.role + '</role>' + content + '<|role_end|>' }}{%- mark -%}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<role>ASSISTANT</role>' }}
    {%- if enable_thinking %}
        {{- '\n<think>' }}
    {%- else %}
        {{- '\n<think></think>' }}
    {%- endif %}
{%- endif %}"##;

        // 1. templates::compile must require `{%- mark -%}` annotations and succeed on annotated source.
        let unannotated = ANNOTATED_TEMPLATE.replace("{%- mark -%}", "");
        assert!(crate::frontend::templates::compile(&unannotated).is_err());
        let compiled = crate::frontend::templates::compile(ANNOTATED_TEMPLATE).unwrap();
        assert_eq!(compiled.annotation_spans().len(), 6);

        // 2. Load a real Frontend with the annotated template (goes through templates::compile).
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-bailing-tpl-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                [
                    "<|image_pad|>",
                    "<|video_pad|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                    "<role>",
                    "</role>",
                    "<|role_end|>",
                    "<think>",
                    "</think>",
                ]
                .map(|t| tokenizers::AddedToken::from(t, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", ANNOTATED_TEMPLATE.as_bytes())),
            },
            Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(&root).unwrap();

        let img_id = frontend.encode("<|image_pad|>", false).unwrap()[0];
        let vid_id = frontend.encode("<|video_pad|>", false).unwrap()[0];
        let ve_id = frontend.encode("<|vision_end|>", false).unwrap()[0];
        let nl_id = frontend.encode("\n", false).unwrap()[0];
        let processor = ImageProcessor::load(
            bailing_settings(img_id, vid_id),
            ImageLimits {
                max_patches_per_image: 16_384,
                max_total_patches: 16_384,
                patches_per_feature: 4,
                ..ImageLimits::default()
            },
        )
        .unwrap();

        // 3. Single-image chat: 96x64 -> grid (1, 4, 6) -> 6 tokens; verify `<|vision_end|>\n` + exact MRoPE.
        let single_rendered = frontend
            .render_chat(
                &[json!({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe."}]})],
                json!({"add_generation_prompt": true}).as_object().unwrap(),
            )
            .unwrap();
        assert_eq!(
            single_rendered.text,
            "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role><|vision_start|><|image_pad|><|vision_end|>\nDescribe.<|role_end|><role>ASSISTANT</role>\n<think>"
        );
        assert_eq!(single_rendered.message_boundaries.len(), 2);
        let img_96x64 = RgbImage::new(96, 64, vec![64; 96 * 64 * 3]).unwrap();
        let proc_single = processor.process(std::slice::from_ref(&img_96x64)).unwrap();
        let exp_single = processor
            .expand_prompt(&frontend, &single_rendered.token_ids, &proc_single)
            .unwrap();
        assert_eq!(exp_single.token_ids.len(), 68);
        assert_eq!(exp_single.rope_delta, -5);
        let img1_start = exp_single
            .token_ids
            .iter()
            .position(|&t| t == img_id)
            .unwrap();
        assert_eq!(img1_start, 37);
        assert_eq!(exp_single.token_ids[img1_start + 6], ve_id);
        assert_eq!(exp_single.token_ids[img1_start + 7], nl_id);
        assert_eq!(
            &exp_single.position_ids[1][img1_start - 1..img1_start + 9],
            &[36, 37, 37, 37, 37, 37, 37, 38, 39, 40]
        );
        assert_eq!(
            &exp_single.position_ids[2][img1_start - 1..img1_start + 9],
            &[36, 37, 37, 37, 38, 38, 38, 38, 39, 40]
        );
        assert_eq!(
            &exp_single.position_ids[3][img1_start - 1..img1_start + 9],
            &[36, 36, 37, 38, 36, 37, 38, 38, 39, 40]
        );
        assert_eq!(
            [
                *exp_single.position_ids[1].last().unwrap(),
                *exp_single.position_ids[2].last().unwrap(),
                *exp_single.position_ids[3].last().unwrap(),
            ],
            [62, 62, 62]
        );

        // 4. Multi-image chat: 128x192 (6x4=24 tokens) + 96x64 (2x3=6 tokens); verify `\n` after both
        // `<|vision_end|>` markers and exact centered 3D MRoPE across both images and text gap.
        let multi_rendered = frontend
            .render_chat(
                &[json!({"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": "vs"},
                    {"type": "image"},
                    {"type": "text", "text": "?"}
                ]})],
                json!({"add_generation_prompt": true}).as_object().unwrap(),
            )
            .unwrap();
        assert_eq!(
            multi_rendered.text,
            "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role><|vision_start|><|image_pad|><|vision_end|>\nvs<|vision_start|><|image_pad|><|vision_end|>\n?<|role_end|><role>ASSISTANT</role>\n<think>"
        );
        assert_eq!(multi_rendered.message_boundaries.len(), 2);
        let img_128x192 = RgbImage::new(128, 192, vec![128; 128 * 192 * 3]).unwrap();
        let proc_multi = processor.process(&[img_128x192, img_96x64]).unwrap();
        let exp_multi = processor
            .expand_prompt(&frontend, &multi_rendered.token_ids, &proc_multi)
            .unwrap();
        assert_eq!(exp_multi.token_ids.len(), 89);
        assert_eq!(exp_multi.rope_delta, -28);
        let first_start = exp_multi
            .token_ids
            .iter()
            .position(|&t| t == img_id)
            .unwrap();
        let second_start = first_start
            + 24
            + exp_multi.token_ids[first_start + 24..]
                .iter()
                .position(|&t| t == img_id)
                .unwrap();
        assert_eq!((first_start, second_start), (37, 66));
        assert_eq!(exp_multi.token_ids[first_start + 24], ve_id);
        assert_eq!(exp_multi.token_ids[first_start + 25], nl_id);
        assert_eq!(exp_multi.token_ids[second_start + 6], ve_id);
        assert_eq!(exp_multi.token_ids[second_start + 7], nl_id);
        assert_eq!(
            &exp_multi.position_ids[1][first_start + 23..second_start + 7],
            &[37, 38, 39, 40, 41, 42, 43, 43, 43, 43, 43, 43, 44]
        );
        assert_eq!(
            &exp_multi.position_ids[2][first_start + 23..second_start + 7],
            &[40, 38, 39, 40, 41, 42, 43, 43, 43, 44, 44, 44, 44]
        );
        assert_eq!(
            &exp_multi.position_ids[3][first_start + 23..second_start + 7],
            &[39, 38, 39, 40, 41, 42, 42, 43, 44, 42, 43, 44, 44]
        );
        assert_eq!(
            [
                *exp_multi.position_ids[1].last().unwrap(),
                *exp_multi.position_ids[2].last().unwrap(),
                *exp_multi.position_ids[3].last().unwrap(),
            ],
            [60, 60, 60]
        );
    }
}
