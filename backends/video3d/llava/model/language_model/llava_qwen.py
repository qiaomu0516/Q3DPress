#    Copyright 2024 Hao Zhang
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#
#    Modified by the Q3DPress authors (2026) based on Video-3D-LLM to integrate
#    in-decoder Q3DPress visual token compression and source-exact KV caching.


from typing import List, Optional, Tuple, Union, Dict
import json
import logging
import os
import time
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)
from transformers.generation.utils import GenerateOutput

# from ...constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.model.llava_arch import LlavaMetaModel, LlavaMetaForCausalLM
from transformers import Qwen2Config
from .qwen2.modeling_qwen2 import Qwen2Model, Qwen2ForCausalLM
from q3dpress.pruner import Q3DPressPruner


logger = logging.getLogger(__name__)


class LlavaQwenConfig(Qwen2Config):
    model_type = "llava_qwen"


class LlavaQwenModel(LlavaMetaModel, Qwen2Model):
    config_class = LlavaQwenConfig

    def __init__(self, config: Qwen2Config):
        super(LlavaQwenModel, self).__init__(config)
        self.groupcf_inner_pruner = Q3DPressPruner(config)

    def _inner_cache_mode(self):
        return str(getattr(self.config, "mm_pruner_inner_cache_mode", "legacy")).strip().lower()

    @staticmethod
    def _cache_layer_lengths(cache):
        if cache is None:
            return []
        if hasattr(cache, "key_cache"):
            values = cache.key_cache
        elif isinstance(cache, (tuple, list)):
            values = [item[0] if item else None for item in cache]
        else:
            return []
        return [
            int(value.shape[-2])
            if value is not None and getattr(value, "ndim", 0) >= 3
            else 0
            for value in values
        ]

    @staticmethod
    def _cache_seen_tokens(cache):
        if cache is None:
            return None
        value = getattr(cache, "_seen_tokens", None)
        return int(value) if value is not None else None

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        groupcf_enabled = self.groupcf_inner_pruner.should_run(
            past_key_values=past_key_values
        )
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both decoder_input_ids and decoder_inputs_embeds"
            )
        if input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify input_ids or inputs_embeds")

        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing; disabling cache"
            )
            use_cache = False

        past_key_values_length = 0
        use_legacy_cache = False
        if use_cache:
            use_legacy_cache = not isinstance(past_key_values, Cache)
            if use_legacy_cache:
                past_key_values = DynamicCache.from_legacy_cache(past_key_values)
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            compact = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
            position_ids = compact[..., None].repeat(1, 1, 3)
        elif position_ids.dim() == 2:
            position_ids = position_ids[..., None].repeat(1, 1, 3)
        else:
            position_ids = position_ids.long()

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        visual_attention_mask = None
        if groupcf_enabled:
            if attention_mask is not None and attention_mask.ndim == 2:
                visual_attention_mask = attention_mask
            else:
                visual_attention_mask = torch.ones(
                    (batch_size, seq_length),
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )

        if (
            attention_mask is not None
            and self._attn_implementation == "flash_attention_2"
            and use_cache
        ):
            is_padding_right = attention_mask[:, -1].sum().item() != batch_size
            if is_padding_right:
                raise ValueError(
                    "Batched generation with right padding is unsupported by Flash Attention"
                )

        if self._attn_implementation == "flash_attention_2":
            attention_mask = (
                attention_mask
                if attention_mask is not None and 0 in attention_mask
                else None
            )
        elif self._attn_implementation == "sdpa" and not output_attentions:
            attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )
        else:
            attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask,
                (batch_size, seq_length),
                inputs_embeds,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = None
        groupcf_state = (
            self.groupcf_inner_pruner.initialize(
                hidden_states,
                getattr(self.config, "_mm_pruner_llm_merge_visual_spans", None) or [],
                getattr(
                    self.config,
                    "_mm_pruner_llm_merge_visual_patch_masks",
                    None,
                ) or [],
                getattr(
                    self.config,
                    "_mm_pruner_inner_groupcf_group_ids",
                    None,
                ) or [],
                getattr(
                    self.config,
                    "_mm_pruner_inner_groupcf_world_coords",
                    None,
                ) or [],
            )
            if groupcf_enabled
            else None
        )

        groupcf_prune_elapsed = 0.0
        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)


            groupcf_anchor_score = None
            groupcf_group_score = None
            groupcf_score_meta = None
            groupcf_qkv_capture = False
            if (
                groupcf_state is not None
                and self.groupcf_inner_pruner.scores_at(layer_idx)
            ):
                groupcf_qkv_capture = self.groupcf_inner_pruner.install_qkv_capture(
                    decoder_layer, groupcf_state
                )
                if not groupcf_qkv_capture:
                    stage_start = time.perf_counter()
                    scored = self.groupcf_inner_pruner.score_groups(
                        hidden_states,
                        decoder_layer,
                        attention_mask,
                        position_ids,
                        groupcf_state,
                    )
                    groupcf_prune_elapsed += time.perf_counter() - stage_start
                    if scored is not None:
                        (
                            groupcf_anchor_score,
                            groupcf_group_score,
                            groupcf_score_meta,
                        ) = scored

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                )

            hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache = layer_outputs[2 if output_attentions else 1]
            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            if groupcf_qkv_capture:
                scored, capture_elapsed = (
                    self.groupcf_inner_pruner.consume_qkv_capture(decoder_layer)
                )
                groupcf_prune_elapsed += float(capture_elapsed)
                if scored is not None:
                    (
                        groupcf_anchor_score,
                        groupcf_group_score,
                        groupcf_score_meta,
                    ) = scored

            if groupcf_anchor_score is not None and groupcf_group_score is not None:
                stage_start = time.perf_counter()
                (
                    hidden_states,
                    visual_attention_mask,
                    position_ids,
                    groupcf_state,
                    keep_indices,
                ) = self.groupcf_inner_pruner.prune(
                    hidden_states,
                    groupcf_anchor_score,
                    groupcf_group_score,
                    visual_attention_mask,
                    position_ids,
                    groupcf_state,
                    layer_idx,
                    groupcf_score_meta or {},
                )
                groupcf_state["stages"][-1]["kv_cache_compacted"] = False
                groupcf_state["stages"][-1]["kv_cache_policy"] = (
                    "source_exact_layerwise"
                )
                groupcf_prune_elapsed += time.perf_counter() - stage_start

                seq_length = int(hidden_states.shape[1])
                if self._attn_implementation == "flash_attention_2":
                    attention_mask = visual_attention_mask
                    if attention_mask is not None and bool(
                        torch.all(attention_mask == 1).item()
                    ):
                        attention_mask = None
                elif self._attn_implementation == "sdpa" and not output_attentions:
                    attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                        visual_attention_mask,
                        (batch_size, seq_length),
                        hidden_states,
                        0,
                        sliding_window=self.config.sliding_window,
                    )
                else:
                    attention_mask = _prepare_4d_causal_attention_mask(
                        visual_attention_mask,
                        (batch_size, seq_length),
                        hidden_states,
                        0,
                        sliding_window=self.config.sliding_window,
                    )

        if self._inner_cache_mode() == "source_exact" and groupcf_state is not None:
            final_cache = (
                next_decoder_cache
                if next_decoder_cache is not None
                else past_key_values
            )
            groupcf_state["kv_cache_layer_lengths"] = self._cache_layer_lengths(
                final_cache
            )
            groupcf_state["kv_cache_seen_tokens"] = self._cache_seen_tokens(
                final_cache
            )
        if groupcf_state is not None:
            self.config._mm_pruner_inner_groupcf_last_timing = float(
                groupcf_prune_elapsed
            )
            self.config._mm_pruner_inner_groupcf_last_input_tokens = int(
                groupcf_state["initial_visual_tokens"]
            )
            self.config._mm_pruner_inner_groupcf_last_output_tokens = int(
                groupcf_state["span_end"] - groupcf_state["span_start"]
            )
            self.config._mm_pruner_inner_groupcf_last_input_patch_tokens = int(
                groupcf_state["initial_patch_tokens"]
            )
            self.config._mm_pruner_inner_groupcf_last_output_patch_tokens = int(
                groupcf_state["visual_patch_mask"].sum().item()
            )
            self.config._mm_pruner_inner_groupcf_last_input_separator_tokens = int(
                groupcf_state["initial_separator_tokens"]
            )
            self.config._mm_pruner_inner_groupcf_last_output_separator_tokens = int(
                (~groupcf_state["visual_patch_mask"]).sum().item()
            )
            self.config._mm_pruner_inner_groupcf_last_group_count = int(
                groupcf_state["group_count"]
            )
            self.config._mm_pruner_inner_groupcf_last_intermediate_patch_tokens = int(
                groupcf_state["intermediate_patch_tokens"]
            )
            self.config._mm_pruner_inner_groupcf_last_mode = str(
                self.groupcf_inner_pruner.mode
            )
            sequence_original_indices = groupcf_state.get(
                "sequence_original_indices"
            )
            if torch.is_tensor(sequence_original_indices):
                self.config._mm_pruner_inner_groupcf_last_sequence_original_indices = (
                    sequence_original_indices.detach()
                )
        self.groupcf_inner_pruner.log(groupcf_state)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        next_cache = None
        if use_cache:
            next_cache = (
                next_decoder_cache.to_legacy_cache()
                if use_legacy_cache
                else next_decoder_cache
            )
        if not return_dict:
            return tuple(
                value
                for value in (
                    hidden_states,
                    next_cache,
                    all_hidden_states,
                    all_self_attns,
                )
                if value is not None
            )
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class LlavaQwenForCausalLM(Qwen2ForCausalLM, LlavaMetaForCausalLM):
    config_class = LlavaQwenConfig

    def __init__(self, config):
        # super(Qwen2ForCausalLM, self).__init__(config)
        Qwen2ForCausalLM.__init__(self, config)
        config.model_type = "llava_qwen"
        config.rope_scaling = None

        self.model = LlavaQwenModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if hasattr(config, "ground_head_type") and config.ground_head_type is not None:
            self.ground_head_type = config.ground_head_type
            if config.ground_head_type == "mlp":
                # self.ground_head = nn.Sequential(
                #     nn.Linear(config.hidden_size, config.ground_head_hidden_size),
                #     nn.ReLU(),
                #     nn.LayerNorm(config.ground_head_hidden_size),
                #     nn.Linear(config.ground_head_hidden_size, 6)
                # )
                self.ground_head = nn.Sequential(
                    nn.Linear(config.hidden_size, config.hidden_size),
                    nn.ReLU(),
                    nn.LayerNorm(config.hidden_size),
                    nn.Linear(config.hidden_size, config.hidden_size)
                )
            elif config.ground_head_type == "score":
                self.ground_head_temperature = config.ground_head_temperature
                self.ground_head_obj = nn.Sequential(
                    nn.Linear(config.hidden_size, 1024),
                    nn.LayerNorm(1024),
                    nn.ReLU(),
                    nn.Linear(1024, 1024),
                )
                self.ground_head_query = nn.Sequential(
                    nn.Linear(config.hidden_size, 1024),
                    nn.LayerNorm(1024),
                    nn.ReLU(),
                    nn.Linear(1024, 1024),
                )
                self.ground_head_score = nn.Sequential(
                    nn.Linear(1024, 1024),
                    nn.LayerNorm(1024),
                    nn.ReLU(),
                    nn.Linear(1024, 1),
                )
            elif config.ground_head_type == "infonce":
                # self.ground_head_temperature = nn.Parameter(torch.tensor(config.ground_head_temperature))
                try:
                    self.ground_head_temperature = config.ground_head_temperature
                except:
                    self.ground_head_temperature = 0.07
                self.ground_head_zero_target = torch.nn.Parameter(torch.randn(config.hidden_size))

                self.ground_head_obj = nn.Sequential(
                    nn.Linear(config.hidden_size, config.hidden_size),
                    nn.ReLU(),
                    nn.LayerNorm(config.hidden_size),
                    nn.Linear(config.hidden_size, config.hidden_size),
                )
                self.ground_head_query = nn.Sequential(
                    nn.Linear(config.hidden_size, config.hidden_size),
                    nn.ReLU(),
                    nn.LayerNorm(config.hidden_size),
                    nn.Linear(config.hidden_size, config.hidden_size),
                )
            else:
                raise NotImplementedError
        
        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        dpo_forward: Optional[bool] = False,
        cache_position=None,
        video_dict=None,
        use_object_proposals: bool = False,
        box_labels = None,
        scene_id = None,
        scene_ids = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            (input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels, object_features, object_boxes) = \
                self.prepare_inputs_labels_for_multimodal(
                    input_ids, 
                    position_ids, 
                    attention_mask, 
                    past_key_values, 
                    labels, 
                    images, 
                    modalities, 
                    image_sizes, 
                    video_dict,
                    use_object_proposals=use_object_proposals,
                    profile_stats=getattr(self, "_profile_stats", None),
                    scene_id=scene_id if scene_ids is None else scene_ids,
                )

        if use_object_proposals:
            return self.predict_box(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                object_features=object_features,
                object_boxes=object_boxes,
                box_labels=box_labels,
            )
            

        if dpo_forward:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

            hidden_states = outputs[0]
            logits = self.lm_head(hidden_states)
            return logits, labels

        else:
            return super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        modalities: Optional[List[str]] = ["image"],
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if images is not None:
            if self.model.groupcf_inner_pruner.enabled_flag:
                self.model.config._mm_pruner_groupcf_next_position = None
            scene_id = kwargs.pop("scene_id", None)
            scene_ids = kwargs.pop("scene_ids", None)
            (inputs, position_ids, attention_mask, _, inputs_embeds, _, _, _) = self.prepare_inputs_labels_for_multimodal(
                inputs,
                position_ids,
                attention_mask,
                None,
                None,
                images,
                modalities,
                image_sizes=image_sizes,
                video_dict=kwargs.get("video_dict", None),
                profile_stats=getattr(self, "_profile_stats", None),
                scene_id=scene_id if scene_ids is None else scene_ids,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)

        outputs = super().generate(position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)
        return outputs

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs)
        groupcf_enabled = bool(
            getattr(self.config, "mm_pruner_inner_groupcf_enable", False)
        )
        if groupcf_enabled and past_key_values is not None:
            cache_len = 0
            try:
                if hasattr(past_key_values, "get_seq_length"):
                    cache_len = int(past_key_values.get_seq_length(0))
                elif len(past_key_values) > 0:
                    cache_len = int(past_key_values[0][0].shape[-2])
            except Exception:
                cache_len = 0
            cur_ids = inputs.get("input_ids", input_ids)
            cur_len = (
                int(cur_ids.shape[1])
                if cur_ids is not None and getattr(cur_ids, "ndim", 0) >= 2
                else 1
            )
            attn_mask = inputs.get("attention_mask", None)
            if (
                self.model._inner_cache_mode() == "source_exact"
                and cache_len > 0
                and attn_mask is not None
            ):
                try:
                    if bool(torch.all(attn_mask == 1).item()):
                        inputs["attention_mask"] = None
                except Exception:
                    pass
            if cache_len > 0 and cur_ids is not None:
                next_position = getattr(
                    self.model.config,
                    "_mm_pruner_groupcf_next_position",
                    None,
                )
                next_position = (
                    int(next_position) if next_position is not None else cache_len
                )
                inputs["position_ids"] = torch.arange(
                    next_position,
                    next_position + cur_len,
                    dtype=torch.long,
                    device=cur_ids.device,
                ).unsqueeze(0)
                self.model.config._mm_pruner_groupcf_next_position = next_position + cur_len
        if images is not None:
            inputs["images"] = images
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs

    
    def predict_box(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        modalities: Optional[List[str]] = ["image"],
        cache_position=None,
        video_dict=None,
        object_features=None,
        object_boxes=None,
        box_labels=None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )

        # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]
        if labels is not None and int(labels.shape[1]) != int(hidden_states.shape[1]):
            sequence_original_indices = getattr(self.config, "_mm_pruner_inner_groupcf_last_sequence_original_indices", None)
            if (
                torch.is_tensor(sequence_original_indices)
                and int(sequence_original_indices.numel()) == int(hidden_states.shape[1])
                and int(sequence_original_indices.max().item()) < int(labels.shape[1])
            ):
                labels = labels.index_select(
                    1,
                    sequence_original_indices.to(device=labels.device, dtype=torch.long),
                )
            else:
                raise RuntimeError(
                    "An inner visual pruner changed the grounding sequence length without "
                    "providing a compatible original-token mapping."
                )
        ground_locations = (labels >= self.config.ground_token_ids[0]) & (labels <= self.config.ground_token_ids[-1])
        ground_hidden = hidden_states[ground_locations].squeeze(1)
        
        if self.ground_head_type == 'mlp':
            ground_hidden = self.ground_head(ground_hidden).squeeze(0) 
            scores = (ground_hidden * object_features).sum(dim=-1)
        elif self.ground_head_type == 'score':
            obj_feat = self.ground_head_obj(object_features.to(ground_hidden.dtype)) # B, C
            query_feat = self.ground_head_query(ground_hidden) # 1, C
            # sim = (F.normalize(obj_feat) * F.normalize(query_feat)).sum(dim=-1)
            mul_feat = obj_feat * query_feat
            scores = self.ground_head_score(mul_feat) # B, 1
            scores = scores.squeeze(1)

        elif self.ground_head_type == "infonce":
            object_features = torch.cat([object_features, self.ground_head_zero_target.unsqueeze(0)], dim=0)
            obj_feat = self.ground_head_obj(object_features.to(ground_hidden.dtype))
            query_feat = self.ground_head_query(ground_hidden)
            obj_feat = F.normalize(obj_feat)
            query_feat = F.normalize(query_feat)
            scores = (obj_feat * query_feat).sum(dim=-1)

        loss = None
        if box_labels is not None:
            if self.ground_head_type == "infonce":
                if len(box_labels[0]) == 0: # zero-target
                    box_labels[0].append(-1)
                logits = torch.exp(scores / self.ground_head_temperature)
                loss = - torch.log( logits[box_labels[0]].sum() / logits.sum())
                # negative_logits_sum = logits.sum() - logits[box_labels[0]].sum()
                # for idx in box_labels[0]:
                #     loss += - torch.log(logits[idx] / (negative_logits_sum + logits[idx]))
                # loss /= len(box_labels[0])
            else:
                bce_loss_fct = nn.BCEWithLogitsLoss(reduction='none')
                target = torch.zeros_like(scores)
                target[box_labels[0]] = 1
                weight = torch.ones_like(scores)
                if len(box_labels[0]) != 0:
                    weight[box_labels[0]] *= (scores.shape[0] - len(box_labels[0])) / len(box_labels[0])
                
                bce_loss = (bce_loss_fct(scores, target.detach()) * weight).mean()
                loss = bce_loss  
                # nce_loss = 0
                # logits = torch.exp(sim / self.ground_head_temperature)
                # negative_logits_sum = logits.sum() - logits[box_labels[0]].sum()
                # if len(box_labels[0]) != 0:
                #     for idx in box_labels[0]:
                #         nce_loss += - torch.log(logits[idx] / (negative_logits_sum + logits[idx]))
                #     nce_loss /= len(box_labels[0])
                # loss = bce_loss + nce_loss
        return loss, scores

        # loss = None
        # if box_labels is not None:
        #     ## BCE
        #     loss_fct = nn.BCEWithLogitsLoss(reduction='none')
        #     target = torch.zeros_like(scores)
        #     target[box_labels[0]] = 1
        #     weight = torch.ones_like(scores)
        #     weight[box_labels[0]] *= scores.shape[0] - 1
        #     loss = (loss_fct(scores, target.detach()) * weight).mean()
        #     ## CE 
        #     # loss_fct = nn.CrossEntropyLoss()
        #     # loss = loss_fct(scores, box_labels[0]) / self.config.ground_loss_scale


AutoConfig.register("llava_qwen", LlavaQwenConfig)
AutoModelForCausalLM.register(LlavaQwenConfig, LlavaQwenForCausalLM)
