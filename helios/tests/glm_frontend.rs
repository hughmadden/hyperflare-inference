/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "server")]

#[path = "support/templates.rs"]
mod template_fixtures;

use flare_helios::frontend;
use flare_helios::{model, scheduler};
#[path = "support/frontend.rs"]
mod support;

use flare_helios::{
    frontend::{Asset, Frontend, FrontendAssets},
    grammar::GrammarCompiler,
    model::{ModelConfig, SamplingParameters},
    output::{Event, Input, Termination},
    scheduler::SchedulerLimits,
    server::prepare_request,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

#[test]
#[ignore = "requires FLARE_GLM_TEST_SNAPSHOT and FLARE_GLM_FRONTEND_REFERENCE from generate_glm_fixtures.py"]
fn checkpoint_template_tokenization_requests_and_message_boundaries_match_transformers() {
    let snapshot = PathBuf::from(std::env::var_os("FLARE_GLM_TEST_SNAPSHOT").unwrap());
    let asset = |name: &str| {
        let path = snapshot.join(name);
        Asset {
            range: None,
            sha256: format!("{:x}", Sha256::digest(fs::read(&path).unwrap())),
            path,
        }
    };
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset("tokenizer.json"),
            tokens: support::tokens(&asset("tokenizer_config.json")).unwrap(),
            chat_template: Some({
                // The NVIDIA checkpoint's bundled template is annotated in place. The calibrated
                // checkpoint's template is replaced by the canonical source, and the reference
                // fixtures generated from the same snapshot fail if the choice is wrong.
                let patch: serde_json::Value=serde_json::from_str(include_str!("fixtures/templates/glm53/chat_template.patch.json")).unwrap();
                let digest=format!("{:x}",Sha256::digest(fs::read(snapshot.join("chat_template.jinja")).unwrap()));
                let name=if digest==patch["source_sha256"].as_str().unwrap() {"chat_template"} else {"chat_template.zai"};
                let path=template_fixtures::path("glm53", name);
                let contents=fs::read_to_string(&path).unwrap();
                assert_eq!(contents.replace("{%- mark -%}",""),fs::read_to_string(template_fixtures::path("glm53", &format!("{name}.source"))).unwrap());
                Asset {range:None,sha256:format!("{:x}",Sha256::digest(contents.as_bytes())),path}
            }),
        },
        json!({"add_generation_prompt":true})
            .as_object()
            .unwrap()
            .clone(),
    )
    .unwrap();
    let config = ModelConfig {
        completion_token_capacity: 8,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 1048576,
        contract: support::contract("glm53"),
        identity: [9; 32],
        model_id: "glm53".into(),
        limits: SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 1048576,
            prefill_chunk_size: 4096,
            pages: 4096,
            snapshots: 16,
        },
        eos_token_ids: vec![154820, 154827, 154829],
        sampling_ranges: Default::default(),
        sampling_defaults: SamplingParameters::default(),
        max_new_tokens: 128,
        speculative_widths: vec![],
        speculative_fixed_width: None,
        speculative_token_capacity: 0,
        decode_weight_bytes: 0,
        device_pages: None,
    };
    let delimiters =
        model::reasoning_delimiter_tokens(&frontend, &config.contract.frontend).unwrap();
    assert_eq!(
        delimiters,
        [
            (154841, "<think>".to_owned()),
            (154842, "</think>".to_owned())
        ]
    );
    let compiler = GrammarCompiler::new(
        frontend.tokenizer(),
        154880,
        &config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    let reference: Value = serde_json::from_slice(
        &fs::read(std::env::var_os("FLARE_GLM_FRONTEND_REFERENCE").unwrap()).unwrap(),
    )
    .unwrap();
    use flare_helios::frontend::images::{ImageLimits, ImageProcessor, ImageSettings};
    use flare_helios::model::contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout};
    let mut image_config = config.clone();
    image_config.contract.vision = serde_json::from_value(json!({
        "feature_slots": 1, "features_per_request": 8192, "max_images": 4,
        "patches_per_feature": 4, "patch_capacities": [64, 256, 1024, 4096, 16384, 32768]
    })).unwrap();
    image_config.contract.frontend.rejected_tokens = (154832..=154835).chain([154855]).collect();
    image_config.contract.frontend.image_layout = Some(ImageLayoutKind::Glm);
    image_config.contract.frontend.image_preparation = Some(ImagePreparationKind::Glm);
    image_config.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 154854,
        video_feature_token: None,
        span: None,
    });
    let processor = ImageProcessor::load(ImageSettings::Glm {}, ImageLimits {
        max_patches_per_image: 32768, max_total_patches: 128000, patches_per_feature: 4,
        ..ImageLimits::default()
    }).unwrap();
    for case in reference["image_cases"].as_array().unwrap() {
        let prepared = prepare_request(&frontend, Some(&processor), &compiler, &image_config, case["body"].clone()).unwrap();
        model::admission::validate_prompt(&image_config, &prepared.prompt).unwrap();
        assert_eq!(serde_json::to_value(&prepared.prompt.tokens).unwrap(), case["token_ids"]);
        let images = &prepared.prompt.conditioned_inputs;
        assert_eq!(serde_json::to_value(images.iter().map(|image| image.geometry.grid_thw).collect::<Vec<_>>()).unwrap(), case["grid_thw"]);
        assert_eq!(prepared.prompt.conditioning.len(), images.len());
        let indices = &prepared.prompt.data.vision_token_indices;
        let features = images.iter().map(|image| image.geometry.tokens).sum::<usize>();
        assert_eq!(indices.iter().copied().filter(|i| *i >= 0).collect::<Vec<_>>(), (0..features as i32).collect::<Vec<_>>());
        for (token, index) in prepared.prompt.tokens.iter().zip(indices) {
            assert_eq!(*token == 154854, *index >= 0);
        }
        for image in images {
            let pixels = image.materialize().unwrap();
            assert_eq!(pixels.pixel_values.len(), image.geometry.patches * 1176);
            assert!(pixels.interpolation_indices.is_empty());
        }
        let repeated = prepare_request(&frontend, Some(&processor), &compiler, &image_config, case["body"].clone()).unwrap();
        assert_eq!(prepared.prompt.conditioning, repeated.prompt.conditioning);
    }
    // Request text that spells controls stays ordinary text next to a real image: only the
    // image parts become features. The spellings in other request slots are checked against every
    // added token by `ordinary_tokens.rs`.
    let spelled = "é <|image|> <|user|> <|endoftext|> [gMASK] <think> </think> <tool_call> <arg_key> <tool_response>";
    let mut body = reference["image_cases"][0]["body"].clone();
    let parts = body["messages"][1]["content"].as_array_mut().unwrap();
    parts.insert(0, json!({"type":"text", "text":spelled}));
    parts.push(json!({"type":"text", "text":"<|image|>"}));
    let prepared = prepare_request(&frontend, Some(&processor), &compiler, &image_config, body).unwrap();
    model::admission::validate_prompt(&image_config, &prepared.prompt).unwrap();
    let features = prepared.prompt.conditioned_inputs[0].geometry.tokens;
    let feature_token = image_config.contract.frontend.image_tokens.as_ref().unwrap().feature_token;
    assert_eq!(prepared.prompt.tokens.iter().filter(|token| **token == feature_token).count(), features);
    assert!(prepared.prompt.data.vision_token_indices.iter().filter(|i| **i >= 0).count() == features);
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let prepared = prepare_request(&frontend, None, &compiler, &config, case["body"].clone())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        flare_helios::model::admission::validate_prompt(&config, &prepared.prompt).unwrap();
        assert_eq!(
            prepared.rendered_prompt,
            case["rendered"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            serde_json::to_value(&prepared.prompt.tokens).unwrap(),
            case["token_ids"],
            "{name}"
        );
        assert_eq!(serde_json::to_value(&prepared.prompt.message_boundaries).unwrap(),
            case["message_boundaries"], "{name}");
        assert_eq!(
            prepared.output.content.start == flare_helios::output::tagged::OutputStart::Reasoning,
            case["reasoning"].as_bool().unwrap(),
            "{name}"
        );
        assert!(!prepared.output.content.structured, "{name}");
        assert!(prepared.prompt.grammar.is_none(), "{name}");
        let reasoning =
            prepared.output.content.start == flare_helios::output::tagged::OutputStart::Reasoning;
        let mut output = flare_helios::output::OutputPipeline::new(prepared.output);
        let mut events = Vec::new();
        if reasoning {
            events.extend(output.push(Input::Text("analysis")).unwrap());
            events.extend(output.push(Input::Token(154842)).unwrap());
            events.extend(output.push(Input::Text("</think>")).unwrap());
        }
        events.extend(output.push(Input::Text("result")).unwrap());
        events.extend(output.finish(Termination::Eos).unwrap());
        assert_eq!(
            events.last(),
            Some(&Event::Content("result".into())),
            "{name}"
        );
        assert_eq!(
            events.contains(&Event::Reasoning("analysis".into())),
            reasoning,
            "{name}"
        );
        if name == "parallel_tool_results" {
            let text = prepared
                .rendered_prompt
                .split_once("<|assistant|>")
                .unwrap()
                .1
                .split_once("<|observation|>")
                .unwrap()
                .0;
            let tools = case["body"]["chat_template_kwargs"]["tools"]
                .as_array()
                .unwrap()
                .clone();
            let mut output =
                flare_helios::output::OutputPipeline::new(flare_helios::output::OutputConfig {
                    syntax: support::contract("glm53").frontend,
                    control_tokens: vec![],
                    content: flare_helios::output::tagged::OutputConfig {
                        structured: false,
                        start: flare_helios::output::tagged::OutputStart::Content,
                        tools,
                        strip_tool_markup: false,
                    },
                });
            let mut events = Vec::new();
            for character in text.chars() {
                events.extend(output.push(Input::Text(&character.to_string())).unwrap());
            }
            events.extend(output.finish(Termination::Eos).unwrap());
            let arguments: Vec<Value> = events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolArguments { text, .. } => Some(serde_json::from_str(text).unwrap()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                arguments,
                [
                    json!({"city":"Paris α", "count":2}),
                    json!({"city":"London", "count":1})
                ]
            );
        }
    }
    let request = json!({"model":"glm53", "messages":[{"role":"user", "content":[{"type":"image_url", "image_url":{"url":"data:image/png;base64,AA=="}}]}]});
    assert!(prepare_request(&frontend, None, &compiler, &config, request).is_err());
    let structured = prepare_request(&frontend, None, &compiler, &config,
        json!({"model":"glm53", "messages":[{"role":"user", "content":"JSON please"}], "response_format":{"type":"json_object"}})
    ).unwrap();
    assert!(
        structured.output.content.start == flare_helios::output::tagged::OutputStart::Reasoning
    );
    assert!(structured.output.content.structured);
    assert!(structured.prompt.grammar.is_some());
}


fn synthetic_glm_frontend() -> (Frontend, u32, u32, u32, u32, u32, u32) {
    static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "flare-glm54-test-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).unwrap();
    let vocab: tokenizers::models::bpe::Vocab = (0..128)
        .map(|id| ((id as u8 as char).to_string(), id))
        .collect();
    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, vec![])
        .build()
        .unwrap();
    let mut tok = tokenizers::Tokenizer::new(model);
    tok.add_special_tokens(
        [
            "<|begin_of_image|>",
            "<|end_of_image|>",
            "<|begin_of_video|>",
            "<|end_of_video|>",
            "<|image|>",
            "<|video|>",
        ]
        .map(|text| tokenizers::AddedToken::from(text, true)),
    )
    .unwrap();
    let boi = tok.token_to_id("<|begin_of_image|>").unwrap();
    let eoi = tok.token_to_id("<|end_of_image|>").unwrap();
    let bov = tok.token_to_id("<|begin_of_video|>").unwrap();
    let eov = tok.token_to_id("<|end_of_video|>").unwrap();
    let img = tok.token_to_id("<|image|>").unwrap();
    let vid = tok.token_to_id("<|video|>").unwrap();

    let asset = |name: &str, bytes: &[u8]| {
        let path = root.join(name);
        fs::write(&path, bytes).unwrap();
        Asset {
            range: None,
            path,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    };
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
            tokens: Default::default(),
            chat_template: Some(asset(
                "chat_template.jinja",
                b"{% mark %}{{ messages[0].content }}",
            )),
        },
        serde_json::Map::new(),
    )
    .unwrap();
    fs::remove_dir_all(&root).unwrap();
    (frontend, boi, eoi, bov, eov, img, vid)
}

fn synthetic_glm_config(
    position_dimensions: usize,
    image_token: u32,
    video_token: Option<u32>,
) -> ModelConfig {
    use flare_helios::model::contract::{ImageLayoutKind, ImagePreparationKind, ImageTokenLayout};

    let mut config = ModelConfig {
        completion_token_capacity: 8,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 4096,
        contract: support::contract("glm53"),
        identity: [7; 32],
        model_id: "glm54".into(),
        limits: SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 4096,
            prefill_chunk_size: 4096,
            pages: 64,
            snapshots: 4,
        },
        eos_token_ids: vec![0],
        sampling_ranges: Default::default(),
        sampling_defaults: SamplingParameters::default(),
        max_new_tokens: 32,
        speculative_widths: vec![],
        speculative_fixed_width: None,
        speculative_token_capacity: 0,
        decode_weight_bytes: 0,
        device_pages: None,
    };
    config.contract.vocabulary = 1000;
    config.contract.input_vocabulary = 1000;
    config.contract.vision = serde_json::from_value(json!({
        "feature_slots": 4,
        "features_per_request": 8192,
        "max_images": 4,
        "patches_per_feature": 4,
        "patch_capacities": [64, 256, 1024, 4096, 16384, 32768]
    }))
    .unwrap();
    config.contract.frontend.rejected_tokens.clear();
    config.contract.frontend.image_preparation = Some(ImagePreparationKind::Glm);
    config.contract.frontend.image_layout = Some(ImageLayoutKind::Glm);
    config.contract.frontend.position_dimensions = position_dimensions;
    config.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: image_token,
        video_feature_token: video_token,
        span: None,
    });
    config
}

#[test]
fn glm_layout_position_dimensions_zero_bc_and_three_mrope_parity() {
    use flare_helios::frontend::RenderedPrompt;
    use flare_helios::frontend::images::{ImageLimits, ImageProcessor, ImageSettings, RgbImage};

    let (frontend, boi, eoi, _bov, _eov, img_id, _vid_id) = synthetic_glm_frontend();
    let limits = ImageLimits {
        max_patches_per_image: 32_768,
        max_total_patches: 65_536,
        patches_per_feature: 4,
        ..Default::default()
    };
    let processor = ImageProcessor::load(ImageSettings::Glm {}, limits).unwrap();

    // Two distinct non-square images:
    // Image 0: 112x168 -> grid_thw=[1, 12, 8] -> H_m=6, W_m=4 -> 24 tokens, advance=max(6,4)=6
    // Image 1: 168x112 -> grid_thw=[1, 8, 12] -> H_m=4, W_m=6 -> 24 tokens, advance=max(4,6)=6
    let im0 = RgbImage::new(112, 168, vec![10; 112 * 168 * 3]).unwrap();
    let im1 = RgbImage::new(168, 112, vec![20; 168 * 112 * 3]).unwrap();

    let text = "hi<|begin_of_image|><|image|><|end_of_image|>mid<|begin_of_image|><|image|><|end_of_image|>end";
    let rendered = RenderedPrompt {
        text: text.into(),
        token_ids: frontend.encode(text, false).unwrap(),
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };
    let text_only = RenderedPrompt {
        text: "hello".into(),
        token_ids: frontend.encode("hello", false).unwrap(),
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };

    // 1. GLM-5.3 BC: position_dimensions == 0 leaves data.positions empty and rejects stray media
    // markers on media-free prompts even when video_feature_token is None.
    let cfg_bc = synthetic_glm_config(0, img_id, None);
    let prep_bc_text = model::prepare_input(&cfg_bc, &frontend, Some(&processor), &text_only, vec![]).unwrap();
    assert!(prep_bc_text.data.positions.is_empty());
    model::validate_prompt_data(&cfg_bc, &prep_bc_text.tokens, &prep_bc_text.data).unwrap();
    for stray in [
        "<|image|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|video|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    ] {
        let prompt_text = format!("hi {stray} bye");
        let stray_rendered = RenderedPrompt {
            text: prompt_text.clone(),
            token_ids: frontend.encode(&prompt_text, false).unwrap(),
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };
        let err = model::prepare_input(&cfg_bc, &frontend, Some(&processor), &stray_rendered, vec![])
            .err()
            .unwrap_or_else(|| panic!("expected stray marker {stray} to fail closed"))
            .to_string();
        assert!(err.contains("image placeholders require matching image inputs"), "{stray}: {err}");
    }

    let prep_bc_img = model::prepare_input(
        &cfg_bc,
        &frontend,
        Some(&processor),
        &rendered,
        vec![im0.clone(), im1.clone()],
    )
    .unwrap();
    assert!(prep_bc_img.data.positions.is_empty());
    assert_eq!(prep_bc_img.conditioned_inputs.len(), 2);
    model::validate_prompt_data(&cfg_bc, &prep_bc_img.tokens, &prep_bc_img.data).unwrap();

    // 2. GLM-5.4 3D mRoPE: position_dimensions == 3 emits exact Glm4vModel.get_rope_index positions.
    let cfg_3d = synthetic_glm_config(3, img_id, None);
    let prep_3d_text = model::prepare_input(&cfg_3d, &frontend, Some(&processor), &text_only, vec![]).unwrap();
    assert_eq!(
        prep_3d_text.data.positions,
        vec![[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]]
    );
    model::validate_prompt_data(&cfg_3d, &prep_3d_text.tokens, &prep_3d_text.data).unwrap();

    let prep_3d_img = model::prepare_input(
        &cfg_3d,
        &frontend,
        Some(&processor),
        &rendered,
        vec![im0, im1],
    )
    .unwrap();
    model::validate_prompt_data(&cfg_3d, &prep_3d_img.tokens, &prep_3d_img.data).unwrap();

    // Build expected Glm4vModel.get_rope_index positions independently:
    // "hi" (2) + <|begin_of_image|> (1) -> pos 0, 1, 2; cur = 3
    let mut expected_pos: Vec<[i64; 3]> = vec![[0, 0, 0], [1, 1, 1], [2, 2, 2]];
    let mut cur = 3i64;
    // Image 0: H_m=6, W_m=4 -> row-major [cur, cur+y, cur+x], cur += max(6,4) = 6 -> 9
    for y in 0..6 {
        for x in 0..4 {
            expected_pos.push([cur, cur + y, cur + x]);
        }
    }
    cur += 6;
    // <|end_of_image|> + "mid" (3) + <|begin_of_image|> -> 5 text tokens: 9, 10, 11, 12, 13; cur = 14
    for _ in 0..5 {
        expected_pos.push([cur, cur, cur]);
        cur += 1;
    }
    // Image 1: H_m=4, W_m=6 -> row-major [cur, cur+y, cur+x], cur += max(4,6) = 6 -> 20
    for y in 0..4 {
        for x in 0..6 {
            expected_pos.push([cur, cur + y, cur + x]);
        }
    }
    cur += 6;
    // <|end_of_image|> + "end" (3) -> 4 text tokens: 20, 21, 22, 23
    for _ in 0..4 {
        expected_pos.push([cur, cur, cur]);
        cur += 1;
    }
    assert_eq!(prep_3d_img.data.positions, expected_pos);
    assert_eq!(prep_3d_img.tokens[2], boi);
    assert_eq!(prep_3d_img.tokens[2 + 1 + 24], eoi);
    assert_eq!(prep_3d_img.conditioned_inputs.len(), 2);
}

#[test]
fn glm_video_prompt_expansion_timestamps_mrope_and_chunk_splitting() {
    use flare_helios::frontend::RenderedPrompt;
    use flare_helios::frontend::images::{
        ImageDescription, ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource,
        RgbImage,
        video::{VideoFramingKind, VideoInputSettings},
    };
    use std::sync::Arc;

    let (frontend, boi, eoi, bov, eov, img_id, vid_id) = synthetic_glm_frontend();
    let limits = ImageLimits {
        max_patches_per_image: 32_768,
        max_total_patches: 65_536,
        patches_per_feature: 4,
        ..Default::default()
    };
    let video_settings = VideoInputSettings {
        temporal_patch_size: 2,
        chunk_frames: 2,
        fps: 2.0,
        min_frames: 2,
        max_frames: 2048,
        min_pixels: 16 * 2 * 28 * 28,
        max_pixels: 240_000 * 2 * 28 * 28,
        framing: VideoFramingKind::TimestampedBracketed,
    };
    let processor = ImageProcessor::load(ImageSettings::Glm {}, limits)
        .unwrap()
        .with_video_settings(Some(video_settings))
        .unwrap();
    let cfg = synthetic_glm_config(3, img_id, Some(vid_id));

    // Image (112x112 -> H_m=4, W_m=4 -> 16 tokens) + Video (112x168, 2 chunks -> H_m=6, W_m=4 -> 24 tokens/chunk)
    let img = RgbImage::new(112, 112, vec![5; 112 * 112 * 3]).unwrap();
    let img_input = ImageInput {
        description: processor.describe_image(&img).unwrap(),
        source: ImageSource::Decoded(Arc::new(img)),
    };
    let video_geo = processor.video_clip_geometry(112, 168, 2).unwrap();
    assert_eq!(video_geo.grid_thw, [2, 12, 8]);
    assert_eq!(video_geo.tokens, 48);

    // Exercise layout expansion directly via `prepare_image_inputs` with a decoded-like ImageInput
    // for image and a synthetic video ImageDescription (plus timestamped chunk expansion checks).
    let text = "a<|begin_of_image|><|image|><|end_of_image|>b<|begin_of_video|><|video|><|end_of_video|>c";
    let rendered = RenderedPrompt {
        text: text.into(),
        token_ids: frontend.encode(text, false).unwrap(),
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };

    // Verify fail-closed rejection when video settings are absent or modalities mismatch, then
    // check TimestampedBracketed expansion, per-chunk conditioning events, and 3D mRoPE coordinates.
    let no_video_proc = ImageProcessor::load(ImageSettings::Glm {}, limits).unwrap();
    let video_desc = ImageDescription {
        identity: [1; 32],
        width: 112,
        height: 168,
        geometry: video_geo,
        video_chunk_timestamps_ms: vec![250, 1250],
        video_chunk_identities: vec![[2; 32], [3; 32]],
    };
    let dummy_vid_source = ImageSource::Decoded(Arc::new(
        RgbImage::new(112, 168, vec![0; 112 * 168 * 3]).unwrap(),
    ));
    // Video placeholder without video settings fails closed.
    assert!(
        model::prepare_image_inputs(
            &cfg,
            &frontend,
            Some(&no_video_proc),
            &rendered,
            vec![
                img_input.clone(),
                ImageInput {
                    description: video_desc.clone(),
                    source: dummy_vid_source.clone(),
                },
            ],
        )
        .is_err()
    );

    // Stray <|begin_of_video|> / <|end_of_video|> on an image-only prompt without video settings
    // fails closed even when rejected_tokens does not filter them.
    let stray_video_envelope = RenderedPrompt {
        text: "a<|begin_of_image|><|image|><|end_of_image|><|begin_of_video|>x<|end_of_video|>".into(),
        token_ids: frontend
            .encode("a<|begin_of_image|><|image|><|end_of_image|><|begin_of_video|>x<|end_of_video|>", false)
            .unwrap(),
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };
    let img_only_cfg = synthetic_glm_config(3, img_id, None);
    assert!(
        model::prepare_image_inputs(
            &img_only_cfg,
            &frontend,
            Some(&no_video_proc),
            &stray_video_envelope,
            vec![img_input.clone()],
        )
        .is_err()
    );

    // Modality mismatch (<|image|> given video, <|video|> given image) fails closed.
    assert!(
        model::prepare_image_inputs(
            &cfg,
            &frontend,
            Some(&processor),
            &rendered,
            vec![
                ImageInput {
                    description: video_desc.clone(),
                    source: dummy_vid_source.clone(),
                },
                img_input.clone(),
            ],
        )
        .is_err()
    );

    // Full TimestampedBracketed expansion with mixed image + 2-chunk video succeeds validation!
    let prepared = model::prepare_image_inputs(
        &cfg,
        &frontend,
        Some(&processor),
        &rendered,
        vec![
            img_input.clone(),
            ImageInput {
                description: video_desc.clone(),
                source: dummy_vid_source.clone(),
            },
        ],
    )
    .unwrap();
    model::validate_prompt_data(&cfg, &prepared.tokens, &prepared.data).unwrap();

    // Verify exact expanded token sequence:
    // "a" <|begin_of_image|> <|image|>*16 <|end_of_image|> "b"
    // <|begin_of_video|>
    //   <|begin_of_image|> <|image|>*24 <|end_of_image|> "0.2 seconds"
    //   <|begin_of_image|> <|image|>*24 <|end_of_image|> "1.2 seconds"
    // <|end_of_video|> "c"
    let ts0 = frontend.encode("0.2 seconds", false).unwrap();
    let ts1 = frontend.encode("1.2 seconds", false).unwrap();
    let mut expected_tokens = vec![b'a' as u32, boi];
    expected_tokens.extend(std::iter::repeat_n(img_id, 16));
    expected_tokens.extend([eoi, b'b' as u32, bov, boi]);
    expected_tokens.extend(std::iter::repeat_n(img_id, 24));
    expected_tokens.push(eoi);
    expected_tokens.extend(&ts0);
    expected_tokens.push(boi);
    expected_tokens.extend(std::iter::repeat_n(img_id, 24));
    expected_tokens.push(eoi);
    expected_tokens.extend(&ts1);
    expected_tokens.extend([eov, b'c' as u32]);
    assert_eq!(prepared.tokens, expected_tokens);

    // No raw <|video|> token remains; all 16 + 24 + 24 = 64 feature slots use <|image|>.
    assert!(!prepared.tokens.contains(&vid_id));
    let feat_indices: Vec<i32> = prepared
        .data
        .vision_token_indices
        .iter()
        .copied()
        .filter(|&i| i >= 0)
        .collect();
    assert_eq!(feat_indices, (0..64i32).collect::<Vec<_>>());
    for (&tok, &idx) in prepared.tokens.iter().zip(&prepared.data.vision_token_indices) {
        assert_eq!(tok == img_id, idx >= 0);
    }

    // Verify per-chunk ConditioningEvents: 1 for image + 2 for video chunks.
    assert_eq!(prepared.conditioning.len(), 3);
    assert_eq!(prepared.conditioning[0].identity, img_input.description.identity);
    assert_eq!(prepared.conditioning[1].identity, [2; 32]);
    assert_eq!(prepared.conditioning[2].identity, [3; 32]);
    assert_eq!(prepared.tokens[prepared.conditioning[1].position as usize], img_id);
    assert_eq!(prepared.tokens[prepared.conditioning[2].position as usize], img_id);

    // Verify exact 3D mRoPE positions across image + two timestamped video chunks!
    let mut expected_pos: Vec<[i64; 3]> = Vec::new();
    let mut cur = 0i64;
    let push_text = |pos: &mut Vec<[i64; 3]>, cur: &mut i64, n: usize| {
        for _ in 0..n {
            pos.push([*cur, *cur, *cur]);
            *cur += 1;
        }
    };
    let push_grid = |pos: &mut Vec<[i64; 3]>, cur: &mut i64, h: i64, w: i64| {
        for y in 0..h {
            for x in 0..w {
                pos.push([*cur, *cur + y, *cur + x]);
            }
        }
        *cur += h.max(w);
    };
    push_text(&mut expected_pos, &mut cur, 2); // "a", <|begin_of_image|>
    push_grid(&mut expected_pos, &mut cur, 4, 4); // image 4x4
    push_text(&mut expected_pos, &mut cur, 4); // <|end_of_image|>, "b", <|begin_of_video|>, <|begin_of_image|>
    push_grid(&mut expected_pos, &mut cur, 6, 4); // video chunk 0 (6x4)
    push_text(&mut expected_pos, &mut cur, 1 + ts0.len() + 1); // <|end_of_image|>, "0.2 seconds", <|begin_of_image|>
    push_grid(&mut expected_pos, &mut cur, 6, 4); // video chunk 1 (6x4)
    push_text(&mut expected_pos, &mut cur, 1 + ts1.len() + 2); // <|end_of_image|>, "1.2 seconds", <|end_of_video|>, "c"
    assert_eq!(prepared.data.positions, expected_pos);

    // Verify Contiguous video framing fallback advances temporal axis 0..T.
    let contiguous_proc = ImageProcessor::load(ImageSettings::Glm {}, limits)
        .unwrap()
        .with_video_settings(Some(VideoInputSettings {
            framing: VideoFramingKind::Contiguous,
            ..video_settings
        }))
        .unwrap();
    let video_only = RenderedPrompt {
        text: "x<|begin_of_video|><|video|><|end_of_video|>y".into(),
        token_ids: frontend.encode("x<|begin_of_video|><|video|><|end_of_video|>y", false).unwrap(),
        message_boundaries: vec![],
        image_sources: vec![],
        image_checkpoint_hints: vec![],
        ordinary: vec![],
    };
    let contig = model::prepare_image_inputs(
        &cfg,
        &frontend,
        Some(&contiguous_proc),
        &video_only,
        vec![ImageInput {
            description: video_desc,
            source: dummy_vid_source,
        }],
    )
    .unwrap();
    model::validate_prompt_data(&cfg, &contig.tokens, &contig.data).unwrap();
    assert_eq!(contig.tokens.len(), 2 + 48 + 2);
    // Chunk 0 (indices 2..26): T=2, H=2..8, W=2..6; Chunk 1 (indices 26..50): T=3, H=2..8, W=2..6.
    assert_eq!(contig.data.positions[2], [2, 2, 2]);
    assert_eq!(contig.data.positions[25], [2, 7, 5]);
    assert_eq!(contig.data.positions[26], [3, 2, 2]);
    assert_eq!(contig.data.positions[49], [3, 7, 5]);
    // After contiguous video: cur = 2 + max(T=2, H=6, W=4) = 8.
    assert_eq!(contig.data.positions[50], [8, 8, 8]);
    assert_eq!(contig.data.positions[51], [9, 9, 9]);

    // TimestampedBracketed framing must fail closed when video_chunk_timestamps_ms is empty.
    let empty_ts_desc = ImageDescription {
        identity: [4; 32],
        width: 112,
        height: 168,
        geometry: video_geo,
        video_chunk_timestamps_ms: Vec::new(),
        video_chunk_identities: vec![[5; 32], [6; 32]],
    };
    let err = model::prepare_image_inputs(
        &cfg,
        &frontend,
        Some(&processor),
        &video_only,
        vec![ImageInput {
            description: empty_ts_desc,
            source: ImageSource::Decoded(Arc::new(
                RgbImage::new(112, 168, vec![0; 112 * 168 * 3]).unwrap(),
            )),
        }],
    )
    .err()
    .expect("expected empty timestamps to fail")
    .to_string();
    assert!(
        err.contains("video timestamp count does not match temporal chunk count"),
        "{err}"
    );
}


fn glm54_reference_frontend(fixture: &Value) -> Frontend {
    let mut vocab: tokenizers::models::bpe::Vocab = Default::default();
    let mut next_id = 90_000u32;

    // Insert exact real GLM-5.4 token IDs for every single-character/multi-character piece used
    // in timestamp labels, plus intermediate BPE merge prefixes so `" seconds"` merges to 6486.
    let mut merges: Vec<(String, String)> = Vec::new();
    for entry in fixture["timestamp_labels"].as_object().unwrap().values() {
        let ids = entry["ids"].as_array().unwrap();
        let pieces = entry["pieces"].as_array().unwrap();
        for (id_val, piece_val) in ids.iter().zip(pieces.iter()) {
            let id = id_val.as_u64().unwrap() as u32;
            let piece = piece_val.as_str().unwrap();
            let chars: Vec<char> = piece.chars().collect();
            if chars.len() == 1 {
                vocab.insert(piece.to_owned(), id);
            } else {
                let mut acc = chars[0].to_string();
                vocab.entry(acc.clone()).or_insert_with(|| {
                    let cur = next_id;
                    next_id += 1;
                    cur
                });
                for (i, ch) in chars.iter().enumerate().skip(1) {
                    let rhs = ch.to_string();
                    vocab.entry(rhs.clone()).or_insert_with(|| {
                        let cur = next_id;
                        next_id += 1;
                        cur
                    });
                    let merged = format!("{acc}{rhs}");
                    if i + 1 == chars.len() {
                        vocab.insert(merged.clone(), id);
                    } else {
                        vocab.entry(merged.clone()).or_insert_with(|| {
                            let cur = next_id;
                            next_id += 1;
                            cur
                        });
                    }
                    let pair = (acc.clone(), rhs);
                    if !merges.contains(&pair) {
                        merges.push(pair);
                    }
                    acc = merged;
                }
            }
        }
    }

    let specials = fixture["special_tokens"].as_object().unwrap();
    for (name, id_val) in specials {
        vocab.insert(name.clone(), id_val.as_u64().unwrap() as u32);
    }

    let model = tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .unwrap();
    let mut tok = tokenizers::Tokenizer::new(model);
    let added: Vec<tokenizers::AddedToken> = specials
        .keys()
        .map(|name| tokenizers::AddedToken::from(name.as_str(), true))
        .collect();
    tok.add_special_tokens(added).unwrap();

    // Verify every special token and every timestamp label encodes to the exact real GLM-5.4 IDs.
    for (name, id_val) in specials {
        assert_eq!(
            tok.encode(name.as_str(), false).unwrap().get_ids(),
            &[id_val.as_u64().unwrap() as u32],
            "special token {name}"
        );
    }
    for (label, entry) in fixture["timestamp_labels"].as_object().unwrap() {
        let expected: Vec<u32> = entry["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(
            tok.encode(label.as_str(), false).unwrap().get_ids(),
            expected.as_slice(),
            "timestamp label {label}"
        );
    }

    static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let root = std::env::temp_dir().join(format!(
        "flare-glm54-ref-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    fs::create_dir_all(&root).unwrap();
    let asset = |name: &str, bytes: &[u8]| {
        let path = root.join(name);
        fs::write(&path, bytes).unwrap();
        Asset {
            range: None,
            path,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        }
    };
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: asset("tokenizer.json", tok.to_string(false).unwrap().as_bytes()),
            tokens: Default::default(),
            chat_template: Some(asset(
                "chat_template.jinja",
                b"{% mark %}{{ messages[0].content }}",
            )),
        },
        serde_json::Map::new(),
    )
    .unwrap();
    fs::remove_dir_all(&root).unwrap();
    frontend
}

#[test]
fn canonical_transformers_glm54_video_preprocessing_prompt_expansion_and_3d_mrope_match() {
    use flare_helios::frontend::RenderedPrompt;
    use flare_helios::frontend::images::{
        ImageDescription, ImageInput, ImageLimits, ImageProcessor, ImageSettings, ImageSource,
        RgbImage,
        video::{VideoFramingKind, VideoInputSettings},
    };
    use std::sync::Arc;

    let fixture: Value =
        serde_json::from_str(include_str!("../../tests/frontend/glm54_video.json")).unwrap();
    let hash_bytes = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    let pixels_per_token = 2 * 28 * 28usize;

    let make_processor = |min_tokens: usize, max_tokens: usize| {
        let limits = ImageLimits {
            max_patches_per_image: 65_536,
            max_total_patches: 1_000_000,
            patches_per_feature: 4,
            ..Default::default()
        };
        let video_settings = VideoInputSettings {
            temporal_patch_size: 2,
            chunk_frames: 2,
            fps: 2.0,
            min_frames: 2,
            max_frames: 2048,
            min_pixels: min_tokens * pixels_per_token,
            max_pixels: max_tokens * pixels_per_token,
            framing: VideoFramingKind::TimestampedBracketed,
        };
        ImageProcessor::load(ImageSettings::Glm {}, limits)
            .unwrap()
            .with_video_settings(Some(video_settings))
            .unwrap()
    };

    // 1. Canonical Glm5NextVideoProcessor.smart_resize geometry parity across all clip shapes/budgets.
    for case in fixture["geometry_cases"].as_array().unwrap() {
        let width = case["width"].as_u64().unwrap() as usize;
        let height = case["height"].as_u64().unwrap() as usize;
        let num_frames = case["num_frames"].as_u64().unwrap() as usize;
        let min_tokens = case["min_image_tokens"].as_u64().unwrap() as usize;
        let max_tokens = case["max_image_tokens"].as_u64().unwrap() as usize;
        let chunk_count = num_frames.div_ceil(2);
        let proc = make_processor(min_tokens, max_tokens);
        let clip_geo = proc.video_clip_geometry(width, height, chunk_count).unwrap();
        assert_eq!(
            clip_geo.height,
            case["aligned_height"].as_u64().unwrap() as usize,
            "{width}x{height}@{num_frames}"
        );
        assert_eq!(
            clip_geo.width,
            case["aligned_width"].as_u64().unwrap() as usize,
            "{width}x{height}@{num_frames}"
        );
        assert_eq!(
            json!(clip_geo.grid_thw),
            case["grid_thw"],
            "{width}x{height}@{num_frames}"
        );
    }

    // 2. Canonical Glm5NextVideoProcessor pixel/tubelet + 2D vision position parity on textured clips.
    let frame_pattern = |width: usize, height: usize, frame_idx: usize, seed: usize| {
        let pixels = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        ((x * 7 + frame_idx * 19 + seed * 31) % 256) as u8,
                        ((y * 11 + frame_idx * 23 + seed * 13) % 256) as u8,
                        ((x + y * 3 + frame_idx * 29 + seed * 17) % 256) as u8,
                    ]
                })
            })
            .collect();
        RgbImage::new(width, height, pixels).unwrap()
    };

    for case in fixture["video_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let seed = case["seed"].as_u64().unwrap() as usize;
        let width = case["width"].as_u64().unwrap() as usize;
        let height = case["height"].as_u64().unwrap() as usize;
        let num_frames = case["num_frames"].as_u64().unwrap() as usize;
        let min_tokens = case["min_image_tokens"].as_u64().unwrap() as usize;
        let max_tokens = case["max_image_tokens"].as_u64().unwrap() as usize;
        let chunk_count = num_frames.div_ceil(2);
        let proc = make_processor(min_tokens, max_tokens);

        let clip_geo = proc.video_clip_geometry(width, height, chunk_count).unwrap();
        assert_eq!(json!(clip_geo.grid_thw), case["grid_thw"], "{name}");
        let chunk_geo = proc.video_chunk_geometry(width, height, chunk_count).unwrap();

        let frames: Vec<RgbImage> = (0..num_frames)
            .map(|idx| frame_pattern(width, height, idx, seed))
            .collect();
        let expected_chunks = case["chunk_pixels_sha256"].as_array().unwrap();
        assert_eq!(expected_chunks.len(), chunk_count, "{name}");

        let mut all_pixel_bytes = Vec::new();
        for chunk_idx in 0..chunk_count {
            let f0 = &frames[chunk_idx * 2];
            let chunk_refs: Vec<&RgbImage> = if chunk_idx * 2 + 1 < num_frames {
                vec![f0, &frames[chunk_idx * 2 + 1]]
            } else {
                vec![f0]
            };
            let processed = proc
                .process_video_chunk(&chunk_refs, chunk_geo, Some(chunk_count))
                .unwrap();
            let px_bytes: Vec<u8> = processed
                .pixel_values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash_bytes(&px_bytes),
                expected_chunks[chunk_idx].as_str().unwrap(),
                "{name} chunk {chunk_idx} pixel_values"
            );
            all_pixel_bytes.extend_from_slice(&px_bytes);

            let pos_bytes: Vec<u8> = processed
                .position_ids
                .iter()
                .flatten()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            assert_eq!(
                hash_bytes(&pos_bytes),
                case["chunk_positions_sha256"].as_str().unwrap(),
                "{name} chunk {chunk_idx} position_ids"
            );

            // When content fits without scaling (multi_chunk_clamp / non_aligned_pad_2chunks /
            // odd_trailing_frame / small_odd_sampled_1fps), pre-resized decoded path must match
            // Transformers bit-for-bit too.
            if matches!(
                name,
                "multi_chunk_clamp"
                    | "non_aligned_pad_2chunks"
                    | "odd_trailing_frame"
                    | "small_odd_sampled_1fps"
            ) {
                let decoded = proc.process_video_chunk(&chunk_refs, chunk_geo, None).unwrap();
                assert_eq!(decoded.pixel_values, processed.pixel_values, "{name} decoded parity");
            }
        }
        assert_eq!(
            hash_bytes(&all_pixel_bytes),
            case["pixels_sha256"].as_str().unwrap(),
            "{name} full clip pixel_values"
        );
    }

    // 3. Canonical Glm5NextProcessor prompt token expansion + Glm4vModel.get_rope_index 3D mRoPE.
    let frontend = glm54_reference_frontend(&fixture);
    let specials = fixture["special_tokens"].as_object().unwrap();
    let img_id = specials["<|image|>"].as_u64().unwrap() as u32;
    let vid_id = specials["<|video|>"].as_u64().unwrap() as u32;
    let proc = make_processor(16, 240_000);

    let mut cfg = synthetic_glm_config(3, img_id, Some(vid_id));
    cfg.contract.vocabulary = 154_880;
    cfg.contract.input_vocabulary = 154_880;

    for case in fixture["prompt_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let unexpanded_ids: Vec<u32> = case["unexpanded_input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let rendered = RenderedPrompt {
            text: case["raw_text"].as_str().unwrap().to_owned(),
            token_ids: unexpanded_ids.clone(),
            message_boundaries: vec![],
            image_sources: vec![],
            image_checkpoint_hints: vec![],
            ordinary: vec![],
        };

        // Construct inputs in placeholder appearance order.
        let mut img_iter = case["images"].as_array().unwrap().iter();
        let mut vid_iter = case["videos"].as_array().unwrap().iter();
        let mut inputs = Vec::new();
        let mut next_seed = 1u8;
        for &tok in &unexpanded_ids {
            if tok == img_id {
                let spec = img_iter.next().unwrap();
                let w = spec["width"].as_u64().unwrap() as usize;
                let h = spec["height"].as_u64().unwrap() as usize;
                let rgb = RgbImage::new(w, h, vec![next_seed; w * h * 3]).unwrap();
                next_seed += 1;
                inputs.push(ImageInput {
                    description: proc.describe_image(&rgb).unwrap(),
                    source: ImageSource::Decoded(Arc::new(rgb)),
                });
            } else if tok == vid_id {
                let spec = vid_iter.next().unwrap();
                let w = spec["width"].as_u64().unwrap() as usize;
                let h = spec["height"].as_u64().unwrap() as usize;
                let frame_pts_secs: Vec<f64> = spec["frame_pts_secs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                let ts_ms = flare_helios::frontend::images::video::chunk_timestamps_ms_for_mode(
                    &frame_pts_secs,
                    2,
                    flare_helios::frontend::images::video::ChunkTimestampMode::ChunkStart,
                );
                let expected_ts_ms: Vec<u64> = spec["chunk_timestamps_ms"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap())
                    .collect();
                assert_eq!(ts_ms, expected_ts_ms, "{name} ChunkStart frame-PTS parity");
                let midpoint_ts_ms =
                    flare_helios::frontend::images::video::chunk_timestamps_ms_for_mode(
                        &frame_pts_secs,
                        2,
                        flare_helios::frontend::images::video::ChunkTimestampMode::Midpoint,
                    );
                assert_ne!(ts_ms, midpoint_ts_ms, "{name} Midpoint would shift GLM labels");
                let chunk_count = ts_ms.len();
                let geo = proc.video_clip_geometry(w, h, chunk_count).unwrap();
                let chunk_ids: Vec<[u8; 32]> = (0..chunk_count)
                    .map(|c| [next_seed.wrapping_add(c as u8); 32])
                    .collect();
                next_seed = next_seed.wrapping_add(chunk_count as u8 + 1);
                inputs.push(ImageInput {
                    description: ImageDescription {
                        identity: [next_seed; 32],
                        width: w,
                        height: h,
                        geometry: geo,
                        video_chunk_timestamps_ms: ts_ms,
                        video_chunk_identities: chunk_ids,
                    },
                    source: ImageSource::Decoded(Arc::new(
                        RgbImage::new(w, h, vec![0; w * h * 3]).unwrap(),
                    )),
                });
            }
        }
        assert!(img_iter.next().is_none() && vid_iter.next().is_none(), "{name}");

        let prepared =
            model::prepare_image_inputs(&cfg, &frontend, Some(&proc), &rendered, inputs).unwrap();
        model::validate_prompt_data(&cfg, &prepared.tokens, &prepared.data).unwrap();

        let expected_tokens: Vec<u32> = case["expanded_input_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(prepared.tokens, expected_tokens, "{name} expanded tokens");

        let expected_positions: Vec<[i64; 3]> = case["positions_3d"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let a = row.as_array().unwrap();
                [
                    a[0].as_i64().unwrap(),
                    a[1].as_i64().unwrap(),
                    a[2].as_i64().unwrap(),
                ]
            })
            .collect();
        assert_eq!(prepared.data.positions, expected_positions, "{name} 3D mRoPE positions");

        let mm_types: Vec<i64> = case["mm_token_type_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(mm_types.len(), prepared.data.vision_token_indices.len(), "{name}");
        for (&mm_t, &vis_idx) in mm_types.iter().zip(&prepared.data.vision_token_indices) {
            assert_eq!(mm_t > 0, vis_idx >= 0, "{name} mm_token_type_ids parity");
        }
    }
}
