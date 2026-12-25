/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::model::PromptData;
use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{ImageDescription, ImageProcessor},
    },
    model::PreparedInput,
};

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
) -> Result<PreparedInput> {
    let image_ids = frontend.encode("<|image_pad|>", false)?;
    let video_ids = frontend.encode("<|video_pad|>", false)?;
    let placeholders = [image_ids.as_slice(), video_ids.as_slice()].concat();
    let (tokens, positions, vision_token_indices, conditioning, token_expansions) =
        if images.is_empty() {
            if rendered
                .token_ids
                .iter()
                .any(|id| placeholders.contains(id))
            {
                return Err(
                    "image/video placeholders require matching supported image inputs".into(),
                );
            }
            let positions = (0..rendered.token_ids.len())
                .map(|position| [position as i64; 3])
                .collect();
            let indices = vec![-1; rendered.token_ids.len()];
            (
                rendered.token_ids.clone(),
                positions,
                indices,
                Vec::new(),
                Vec::new(),
            )
        } else {
            let [image_token] = image_ids.as_slice() else {
                return Err("image placeholder must encode one token".into());
            };
            let image_token = *image_token;
            let processor = processor.ok_or("image processing is unavailable")?;
            let processed = processor.describe_inputs(images)?;
            let expanded = processor.expand_prompt(frontend, &rendered.token_ids, &processed)?;
            let positions = (0..expanded.token_ids.len())
                .map(|position| {
                    [
                        expanded.position_ids[1][position],
                        expanded.position_ids[2][position],
                        expanded.position_ids[3][position],
                    ]
                })
                .collect();
            let mut conditioning = Vec::with_capacity(images.len());
            let mut token_expansions = Vec::with_capacity(images.len());
            let mut vision_token_indices = Vec::with_capacity(expanded.token_ids.len());
            let (mut image, mut expanded_pos, mut feature_index) = (0usize, 0usize, 0i32);
            for (source_index, &token) in rendered.token_ids.iter().enumerate() {
                if token != image_token {
                    vision_token_indices.push(-1);
                    expanded_pos += 1;
                    continue;
                }
                let source = images
                    .get(image)
                    .ok_or("expanded image spans do not match input image count")?;
                let count = processed.geometry[image].tokens;
                conditioning.push(ConditioningEvent {
                    position: expanded_pos as u64,
                    identity: source.identity,
                });
                token_expansions.push((source_index, count - 1));
                for _ in 0..count {
                    vision_token_indices.push(feature_index);
                    feature_index += 1;
                }
                expanded_pos += count;
                image += 1;
            }
            if image != images.len() || expanded_pos != expanded.token_ids.len() {
                return Err("expanded image spans do not match input image count".into());
            }
            (
                expanded.token_ids,
                positions,
                vision_token_indices,
                conditioning,
                token_expansions,
            )
        };
    Ok(PreparedInput {
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices,
            spans: Vec::new(),
            ..PromptData::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}
