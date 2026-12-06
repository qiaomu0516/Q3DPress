# Copyright 2026 Q3DPress Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Q3DPress two-stage visual token compression inside the Qwen2 decoder."""

import json
import math
import os
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _get_env(primary: str, legacy: str, default: str) -> str:
    value = os.environ.get(primary)
    if value is not None:
        return value
    return os.environ.get(legacy, default)


@torch.no_grad()
def spatial_higher_cf_select_optimized(
    candidate_tokens: torch.Tensor,
    candidate_scores: torch.Tensor,
    anchor_coords: torch.Tensor,
    final_keep_count: int,
    spatial_sigma: float,
):
    """Vectorized Stage-II Spatial-Aware Redundancy Pruning (SRP) selector."""
    candidate_count = int(candidate_tokens.shape[0])
    if candidate_tokens.ndim != 2:
        raise ValueError("candidate_tokens must have shape [M, D]")
    if tuple(candidate_scores.shape) != (candidate_count,):
        raise ValueError("candidate_scores must have shape [M]")
    if tuple(anchor_coords.shape) != (candidate_count, 3):
        raise ValueError("anchor_coords must have shape [M, 3]")
    if not 1 <= int(final_keep_count) <= candidate_count:
        raise ValueError("final_keep_count must be in [1, M]")
    if float(spatial_sigma) <= 0.0:
        raise ValueError("spatial_sigma must be positive")

    normalized = F.normalize(candidate_tokens.float(), p=2, dim=-1, eps=1e-8)
    redundancy_matrix = torch.matmul(normalized, normalized.transpose(0, 1))
    redundancy_matrix.clamp_(min=0.0, max=1.0)
    redundancy_matrix.fill_diagonal_(0.0)

    coords = anchor_coords.float()
    coord_sq = coords.square().sum(dim=-1, keepdim=True)
    distance_sq = coord_sq + coord_sq.transpose(0, 1)
    distance_sq.addmm_(coords, coords.transpose(0, 1), beta=1.0, alpha=-2.0)
    distance_sq.clamp_min_(0.0)
    distance_sq.mul_(-0.5 / (float(spatial_sigma) ** 2)).exp_()
    redundancy_matrix.mul_(distance_sq)

    scores = candidate_scores.float()
    # Row g may only be suppressed by column j when I_j > I_g.
    higher_cf = scores.unsqueeze(0) > scores.unsqueeze(1)
    redundancy_matrix.masked_fill_(~higher_cf, 0.0)
    redundancy, suppressor_indices = redundancy_matrix.max(dim=-1)
    utility = scores.clamp_min(0.0) * (1.0 - redundancy)
    selected_indices = torch.topk(
        utility, k=int(final_keep_count), largest=True, sorted=False
    ).indices
    return selected_indices, redundancy, utility, suppressor_indices


class Q3DPressPruner:
    """Query-aware group selection (QGS), anchored fusion (AGF), and spatial pruning (SRP)."""

    def __init__(self, config):
        self.config = config
        self.enabled_flag = bool(
            getattr(config, "mm_pruner_inner_groupcf_enable", False)
        )
        self.keep_ratio = min(
            max(float(getattr(config, "mm_pruner_inner_groupcf_keep_ratio", 0.1)), 0.0),
            1.0,
        )
        self.mode = str(
            getattr(config, "mm_pruner_inner_groupcf_mode", "q3dpress")
        ).strip().lower()
        if self.enabled_flag and self.mode not in ("q3dpress", "ours_ts_spatial"):
            raise ValueError(
                f"Unsupported Q3DPress mode '{self.mode}'; expected 'q3dpress'"
            )
        self.intermediate_keep_ratio = min(
            max(
                float(
                    getattr(
                        config,
                        "mm_pruner_inner_groupcf_intermediate_keep_ratio",
                        0.25,
                    )
                ),
                0.0,
            ),
            1.0,
        )
        self.spatial_sigma = float(
            getattr(config, "mm_pruner_inner_groupcf_spatial_sigma", 0.4)
        )
        if self.spatial_sigma <= 0.0:
            raise ValueError("Q3DPress spatial_sigma must be positive")
        # Zero-based decoder index: score its input, run it in full, then compress.
        self.pruning_layer = max(
            0, int(getattr(config, "mm_pruner_inner_groupcf_layer", 2))
        )
        self.merge_alpha = float(
            getattr(config, "mm_pruner_inner_groupcf_merge_alpha", 1.0)
        )
        if not 0.0 <= self.merge_alpha <= 1.0:
            raise ValueError("Q3DPress merge_alpha must lie in [0, 1]")
        self.separator_mode = str(
            getattr(config, "mm_pruner_inner_groupcf_separator_mode", "all")
        ).strip().lower()
        if self.enabled_flag and self.separator_mode != "all":
            raise ValueError(
                "Q3DPress currently requires separator_mode='all'"
            )
        self.cache_mode = str(
            getattr(config, "mm_pruner_inner_cache_mode", "source_exact")
        ).strip().lower()
        if self.enabled_flag and self.cache_mode != "source_exact":
            raise ValueError(
                "Q3DPress currently requires inner_cache_mode='source_exact'"
            )

    def should_run(self, past_key_values=None) -> bool:
        if not self.enabled_flag:
            return False
        if past_key_values is None:
            return True
        for attr in ("get_seq_length", "get_usable_length"):
            fn = getattr(past_key_values, attr, None)
            if fn is None:
                continue
            try:
                length = fn(0) if attr == "get_usable_length" else fn()
                if int(length) > 0:
                    return False
            except Exception:
                continue
        return True

    @property
    def requires_cache_disable(self) -> bool:
        return False

    def scores_at(self, layer_index: int) -> bool:
        return int(layer_index) == self.pruning_layer

    @torch.no_grad()
    def initialize(
        self,
        hidden_states: torch.Tensor,
        spans,
        patch_masks=None,
        group_ids_list=None,
        world_coords_list=None,
    ) -> Optional[Dict]:
        if hidden_states is None or hidden_states.ndim != 3:
            return None
        if int(hidden_states.shape[0]) != 1 or not spans or len(spans) != 1:
            return None
        batch, start, end = spans[0]
        start, end = int(start), int(end)
        seq_len = int(hidden_states.shape[1])
        if int(batch) != 0 or start < 0 or end <= start or end >= seq_len:
            return None
        if not patch_masks or len(patch_masks) != 1:
            raise ValueError("Q3DPress requires one visual patch mask")
        patch_mask = patch_masks[0]
        if not torch.is_tensor(patch_mask) or int(patch_mask.numel()) != end - start:
            raise ValueError("Q3DPress visual span and patch mask disagree")
        patch_mask = patch_mask.to(
            device=hidden_states.device, dtype=torch.bool
        ).reshape(-1)
        patch_tokens = int(patch_mask.sum().item())
        if not group_ids_list or len(group_ids_list) != 1:
            raise ValueError("Q3DPress requires one voxel group-id tensor")
        group_ids = group_ids_list[0]
        if not torch.is_tensor(group_ids) or int(group_ids.numel()) != patch_tokens:
            raise ValueError(
                "Q3DPress group ids must align one-to-one with visual patches"
            )
        _, group_ids = torch.unique(
            group_ids.to(
                device=hidden_states.device, dtype=torch.long
            ).reshape(-1),
            sorted=True,
            return_inverse=True,
        )
        group_count = int(group_ids.max().item()) + 1
        target = max(1, min(patch_tokens, int(round(patch_tokens * self.keep_ratio))))
        intermediate_target = max(
            target, min(patch_tokens, round(patch_tokens * self.intermediate_keep_ratio))
        )
        if group_count < intermediate_target:
            raise ValueError(
                "Q3DPress one-token-per-group budget exceeds occupied voxel count: "
                f"target={intermediate_target}, groups={group_count}"
            )
        if not world_coords_list or len(world_coords_list) != 1:
            raise ValueError("Q3DPress requires one world-coordinate tensor")
        content_world_coords = world_coords_list[0]
        if (
            not torch.is_tensor(content_world_coords)
            or tuple(content_world_coords.shape) != (patch_tokens, 3)
        ):
            raise ValueError(
                "Q3DPress world coordinates must align with visual patches"
            )
        content_world_coords = content_world_coords.to(
            device=hidden_states.device, dtype=torch.float32
        )
        if not bool(torch.isfinite(content_world_coords).all().item()):
            raise ValueError("Q3DPress coordinates contain non-finite values")

        visual_states = hidden_states[0, start:end][patch_mask]
        text_states = hidden_states[0, end:]
        if int(text_states.shape[0]) == 0:
            raise ValueError("Q3DPress requires text tokens after the visual block")
        rater_scores = torch.zeros(
            text_states.shape[0], device=hidden_states.device, dtype=torch.float32
        )
        scale = visual_states.shape[-1] ** -0.5
        for chunk_start in range(0, visual_states.shape[0], 512):
            chunk = visual_states[chunk_start : chunk_start + 512]
            relation = torch.matmul(chunk, text_states.transpose(0, 1)) * scale
            rater_scores += F.softmax(relation, dim=-1, dtype=torch.float32).sum(0)
        rater_scores /= max(int(visual_states.shape[0]), 1)
        rater_offsets = torch.where(rater_scores >= rater_scores.mean())[0]
        if int(rater_offsets.numel()) == 0:
            rater_offsets = rater_scores.argmax().view(1)

        visual_tokens = end - start
        return {
            "span_start": start,
            "span_end": end,
            "initial_visual_tokens": visual_tokens,
            "initial_patch_tokens": patch_tokens,
            "initial_separator_tokens": visual_tokens - patch_tokens,
            "target_patch_tokens": target,
            "intermediate_patch_tokens": intermediate_target,
            "visual_patch_mask": patch_mask,
            "content_group_ids": group_ids,
            "content_world_coords": content_world_coords,
            "group_count": group_count,
            "grouping_mode": "voxel_3d",
            "rater_offsets": rater_offsets,
            "visual_original_indices": torch.arange(
                visual_tokens, device=hidden_states.device, dtype=torch.long
            ),
            "sequence_original_indices": torch.arange(
                seq_len, device=hidden_states.device, dtype=torch.long
            ),
            "stages": [],
        }

    @torch.no_grad()
    def _score_rater_qkv(
        self,
        rater_queries: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        rater_indices: torch.Tensor,
        state: Dict,
        ranking_name: str,
        reused_qkv: bool,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict]]:
        """Closed-form counterfactual group-removal necessity score (QGS)."""
        device = rater_queries.device
        start, end = int(state["span_start"]), int(state["span_end"])
        patch_mask = state["visual_patch_mask"].to(device=device)
        group_ids = state["content_group_ids"].to(device=device)
        seq_len = int(key_states.shape[-2])
        head_dim = int(rater_queries.shape[-1])
        num_heads = int(rater_queries.shape[1])
        num_groups = int(state["group_count"])

        logits = torch.matmul(rater_queries, key_states.transpose(2, 3))
        logits = logits / math.sqrt(head_dim)
        key_indices = torch.arange(seq_len, device=device)
        causal_mask = (
            key_indices.view(1, 1, 1, -1) > rater_indices.view(1, 1, -1, 1)
        )
        logits = logits.masked_fill(causal_mask, torch.finfo(logits.dtype).min)
        if attention_mask is not None:
            if attention_mask.ndim == 4:
                logits = logits + attention_mask.index_select(2, rater_indices)
            elif attention_mask.ndim == 2:
                logits = logits.masked_fill(
                    ~attention_mask[:, None, None, :].to(dtype=torch.bool),
                    torch.finfo(logits.dtype).min,
                )
            else:
                return None

        probabilities = F.softmax(logits, dim=-1, dtype=torch.float32)
        content_probabilities = probabilities[..., start:end][..., patch_mask]
        anchor_scores = content_probabilities.mean(dim=(0, 1, 2))

        content_values = value_states[..., start:end, :][..., patch_mask, :].float()
        head_scale = content_values.square().mean(dim=(-2, -1)).sqrt()[0]
        head_scale = head_scale.clamp_min(1e-6)
        flat_group_index = (
            torch.arange(num_heads, device=device).unsqueeze(1) * num_groups
            + group_ids.unsqueeze(0)
        ).reshape(-1)
        group_scores = torch.zeros(num_groups, device=device, dtype=torch.float32)

        for rater_index in range(int(rater_indices.numel())):
            rater_probabilities = probabilities[0, :, rater_index, :]
            full_output = (
                torch.matmul(
                    rater_probabilities.unsqueeze(-2).to(value_states.dtype),
                    value_states[0],
                )
                .squeeze(-2)
                .float()
            )
            rater_content_probabilities = content_probabilities[
                0, :, rater_index, :
            ].float()
            group_mass = torch.zeros(
                num_heads * num_groups, device=device, dtype=torch.float32
            )
            group_mass.index_add_(
                0, flat_group_index, rater_content_probabilities.reshape(-1)
            )
            group_mass = group_mass.view(num_heads, num_groups)
            weighted_values = (
                rater_content_probabilities.unsqueeze(-1) * content_values[0]
            )
            group_value = torch.zeros(
                num_heads * num_groups, head_dim, device=device, dtype=torch.float32
            )
            group_value.index_add_(
                0,
                flat_group_index,
                weighted_values.reshape(-1, head_dim),
            )
            group_value = group_value.view(num_heads, num_groups, head_dim)
            denominator = (1.0 - group_mass).clamp_min(1e-6)
            group_delta = (
                group_value - group_mass.unsqueeze(-1) * full_output.unsqueeze(1)
            ) / denominator.unsqueeze(-1)
            influence = group_delta.square().mean(-1).sqrt()
            group_scores += (influence / head_scale.unsqueeze(-1)).mean(0)
        group_scores /= float(rater_indices.numel())

        normalized_group = group_scores / group_scores.sum().clamp_min(1e-12)
        diagnostics = {
            "ranking": ranking_name,
            "rater_count": int(rater_indices.numel()),
            "head_count": num_heads,
            "group_count": num_groups,
            "group_score_entropy": float(
                -(normalized_group * normalized_group.clamp_min(1e-12).log()).sum()
                / math.log(max(num_groups, 2))
            ),
            "patch_attention_mass": float(
                content_probabilities.sum(-1).mean().item()
            ),
        }
        if reused_qkv:
            diagnostics["projected_qkv_reused"] = 1
        return anchor_scores, group_scores, diagnostics

    @torch.no_grad()
    def score_groups(
        self,
        hidden_states: torch.Tensor,
        decoder_layer,
        attention_mask: Optional[torch.Tensor],
        position_ids: torch.Tensor,
        state: Dict,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict]]:
        from llava.model.language_model.qwen2.modeling_qwen2 import (
            apply_rotary_pos_emb,
            repeat_kv,
        )

        end = int(state["span_end"])
        rater_indices = end + state["rater_offsets"]
        seq_len = int(hidden_states.shape[1])
        if int(rater_indices.max().item()) >= seq_len:
            raise ValueError("Q3DPress text-rater index exceeds sequence length")

        attention = decoder_layer.self_attn
        normed = decoder_layer.input_layernorm(hidden_states)
        rater_states = normed.index_select(1, rater_indices)
        query_states = attention.q_proj(rater_states)
        key_states = attention.k_proj(normed)
        value_states = attention.v_proj(normed)
        batch_size = int(hidden_states.shape[0])
        query_states = query_states.view(
            batch_size, rater_indices.numel(), attention.num_heads, attention.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            batch_size, seq_len, attention.num_key_value_heads, attention.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            batch_size, seq_len, attention.num_key_value_heads, attention.head_dim
        ).transpose(1, 2)

        if position_ids.ndim == 2:
            position_ids = position_ids[..., None].repeat(1, 1, 3)
        rater_position_ids = position_ids.index_select(1, rater_indices)
        query_cos, query_sin = attention.rotary_emb(query_states, rater_position_ids)
        query_states, _ = apply_rotary_pos_emb(
            query_states,
            query_states,
            query_cos,
            query_sin,
            rater_position_ids,
        )
        key_cos, key_sin = attention.rotary_emb(key_states, position_ids)
        _, key_states = apply_rotary_pos_emb(
            key_states, key_states, key_cos, key_sin, position_ids
        )
        key_states = repeat_kv(key_states, attention.num_key_value_groups)
        value_states = repeat_kv(value_states, attention.num_key_value_groups)

        return self._score_rater_qkv(
            query_states,
            key_states,
            value_states,
            attention_mask,
            rater_indices,
            state,
            ranking_name="true_group_counterfactual",
            reused_qkv=False,
        )

    @torch.no_grad()
    def score_groups_from_projected_qkv(
        self,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        state: Dict,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, Dict]]:
        """Score groups from the decoder attention's already projected Q/K/V."""
        end = int(state["span_end"])
        rater_indices = end + state["rater_offsets"].to(device=query_states.device)
        seq_len = int(query_states.shape[-2])
        if int(rater_indices.max().item()) >= seq_len:
            raise ValueError("Q3DPress text-rater index exceeds sequence length")
        if int(key_states.shape[-2]) != seq_len or int(value_states.shape[-2]) != seq_len:
            return None

        rater_queries = query_states.index_select(2, rater_indices)
        return self._score_rater_qkv(
            rater_queries,
            key_states,
            value_states,
            attention_mask,
            rater_indices,
            state,
            ranking_name="true_group_counterfactual_reused_qkv",
            reused_qkv=True,
        )

    def install_qkv_capture(self, decoder_layer, state: Dict) -> bool:
        if _get_env("Q3DPRESS_REUSE_QKV", "VIDEO3DLLM_GROUPCF_REUSE_QKV", "1") == "0":
            return False
        attention = decoder_layer.self_attn
        if not bool(getattr(attention, "supports_groupcf_qkv_capture", False)):
            return False

        def capture(query_states, key_states, value_states, attention_mask):
            started = time.perf_counter()
            result = self.score_groups_from_projected_qkv(
                query_states,
                key_states,
                value_states,
                attention_mask,
                state,
            )
            attention._groupcf_score_result = (
                result,
                time.perf_counter() - started,
            )

        attention._groupcf_score_result = None
        attention._groupcf_score_callback = capture
        return True

    @staticmethod
    def consume_qkv_capture(decoder_layer):
        attention = decoder_layer.self_attn
        payload = getattr(attention, "_groupcf_score_result", None)
        attention._groupcf_score_callback = None
        attention._groupcf_score_result = None
        if payload is None:
            raise RuntimeError("Q3DPress projected-QKV capture did not run")
        return payload

    @torch.no_grad()
    def prune(
        self,
        hidden_states: torch.Tensor,
        anchor_scores: torch.Tensor,
        group_scores: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        state: Dict,
        layer_index: int,
        score_diagnostics: Dict,
    ):
        start, end = int(state["span_start"]), int(state["span_end"])
        seq_len = int(hidden_states.shape[1])
        patch_mask = state["visual_patch_mask"]
        patch_indices = torch.where(patch_mask)[0]
        separator_indices = torch.where(~patch_mask)[0]
        group_ids = state["content_group_ids"]
        num_groups = int(state["group_count"])
        target = int(state["target_patch_tokens"])
        intermediate_target = int(state["intermediate_patch_tokens"])

        stage1_group_scores = group_scores.float()
        stage1_group_selector = "counterfactual_remove_score"
        stage1_aggregation = "attention_weighted"

        selected_groups = torch.topk(
            stage1_group_scores,
            k=intermediate_target,
            largest=True,
            sorted=False,
        ).indices
        group_max = torch.full(
            (num_groups,), -torch.inf, device=hidden_states.device
        )
        group_max.scatter_reduce_(
            0, group_ids, anchor_scores.float(), reduce="amax", include_self=True
        )
        content_slots = torch.arange(
            group_ids.numel(), device=hidden_states.device, dtype=torch.long
        )
        sentinel = torch.full_like(content_slots, group_ids.numel())
        anchor_candidates = torch.where(
            anchor_scores.float() == group_max[group_ids], content_slots, sentinel
        )
        group_anchors = torch.full(
            (num_groups,),
            group_ids.numel(),
            device=hidden_states.device,
            dtype=torch.long,
        )
        group_anchors.scatter_reduce_(
            0, group_ids, anchor_candidates, reduce="amin", include_self=True
        )
        selected_anchor_slots = group_anchors[selected_groups]
        selected_anchor_local = patch_indices[selected_anchor_slots]
        order = torch.argsort(selected_anchor_local)
        selected_groups = selected_groups[order]
        selected_anchor_slots = selected_anchor_slots[order]
        selected_anchor_local = selected_anchor_local[order]

        content_hidden = hidden_states[0, start:end][patch_mask]
        token_weights = anchor_scores.float().clamp_min(0.0)
        group_weight_sums = torch.zeros(
            num_groups, device=hidden_states.device, dtype=torch.float32
        )
        group_weight_sums.index_add_(0, group_ids, token_weights)
        zero_weight_groups = group_weight_sums <= 0.0
        if bool(zero_weight_groups.any().item()):
            token_weights = torch.where(
                zero_weight_groups[group_ids],
                torch.ones_like(token_weights),
                token_weights,
            )
            group_weight_sums.zero_()
            group_weight_sums.index_add_(0, group_ids, token_weights)
        normalized_weights = token_weights / group_weight_sums[group_ids].clamp_min(
            1e-12
        )
        group_to_selected = torch.full(
            (num_groups,), -1, device=hidden_states.device, dtype=torch.long
        )
        group_to_selected[selected_groups] = torch.arange(
            intermediate_target, device=hidden_states.device, dtype=torch.long
        )
        selected_slots = group_to_selected[group_ids]
        selected_member_mask = selected_slots >= 0
        group_hidden = torch.zeros(
            intermediate_target,
            hidden_states.shape[-1],
            device=hidden_states.device,
            dtype=torch.float32,
        )
        group_hidden.index_add_(
            0,
            selected_slots[selected_member_mask],
            normalized_weights[selected_member_mask].unsqueeze(-1)
            * content_hidden[selected_member_mask].float(),
        )
        anchor_hidden = content_hidden[selected_anchor_slots].float()
        merged = (
            (1.0 - self.merge_alpha) * anchor_hidden
            + self.merge_alpha * group_hidden
        )
        anchor_norm = anchor_hidden.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        merged_norm = merged.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        norm_ratio_before = merged_norm / anchor_norm
        compressed = (merged * (anchor_norm / merged_norm)).to(hidden_states.dtype)

        candidate_group_scores = stage1_group_scores.index_select(0, selected_groups)
        stage2_start_event = None
        stage2_end_event = None
        if torch.cuda.is_available() and hidden_states.is_cuda:
            stage2_start_event = torch.cuda.Event(enable_timing=True)
            stage2_end_event = torch.cuda.Event(enable_timing=True)
            stage2_start_event.record()

        anchor_coords = state["content_world_coords"].index_select(
            0, selected_anchor_slots
        )
        (
            final_candidate_indices,
            redundancy,
            utility,
            _,
        ) = spatial_higher_cf_select_optimized(
            compressed,
            candidate_group_scores,
            anchor_coords,
            target,
            self.spatial_sigma,
        )
        final_order = torch.argsort(
            selected_anchor_local.index_select(0, final_candidate_indices)
        )
        final_candidate_indices = final_candidate_indices.index_select(0, final_order)
        compressed = compressed.index_select(0, final_candidate_indices)
        selected_groups = selected_groups.index_select(0, final_candidate_indices)
        selected_anchor_slots = selected_anchor_slots.index_select(
            0, final_candidate_indices
        )
        selected_anchor_local = selected_anchor_local.index_select(
            0, final_candidate_indices
        )

        if stage2_end_event is not None:
            stage2_end_event.record()
            self.config._mm_pruner_inner_groupcf_stage2_events = (
                stage2_start_event,
                stage2_end_event,
            )
        selected_redundancy = redundancy.index_select(0, final_candidate_indices)
        stage2_diagnostics = {
            "stage2_mode": "spatial_higher_cf",
            "stage2_candidates": intermediate_target,
            "stage2_output": target,
            "stage2_spatial_sigma": self.spatial_sigma,
            "stage2_redundancy_mean": float(redundancy.mean().item()),
            "stage2_redundancy_p90": float(torch.quantile(redundancy, 0.9).item()),
            "stage2_selected_redundancy_mean": float(
                selected_redundancy.mean().item()
            ),
            "stage2_selected_utility_mean": float(
                utility.index_select(0, final_candidate_indices).mean().item()
            ),
        }

        retained_separator = separator_indices
        retain_local = torch.cat([selected_anchor_local, retained_separator])
        visual_values = torch.cat(
            [
                compressed,
                hidden_states[0, start:end].index_select(0, retained_separator),
            ],
            dim=0,
        )
        visual_order = torch.argsort(retain_local)
        retain_local = retain_local.index_select(0, visual_order)
        compressed_visual = visual_values.index_select(0, visual_order)
        hidden_states = torch.cat(
            [
                hidden_states[:, :start],
                compressed_visual.unsqueeze(0),
                hidden_states[:, end:],
            ],
            dim=1,
        )
        keep_indices = torch.cat(
            [
                torch.arange(start, device=hidden_states.device, dtype=torch.long),
                retain_local + start,
                torch.arange(
                    end, seq_len, device=hidden_states.device, dtype=torch.long
                ),
            ]
        )
        if attention_mask_2d is not None:
            attention_mask_2d = attention_mask_2d.index_select(
                1, keep_indices.to(attention_mask_2d.device)
            )
        if position_ids is not None:
            position_ids = position_ids.index_select(
                1, keep_indices.to(position_ids.device)
            )
            self.config._mm_pruner_groupcf_next_position = (
                int(position_ids.max().item()) + 1
            )

        state["visual_original_indices"] = state[
            "visual_original_indices"
        ].index_select(0, retain_local)
        state["sequence_original_indices"] = state[
            "sequence_original_indices"
        ].index_select(0, keep_indices)
        state["visual_patch_mask"] = patch_mask.index_select(0, retain_local)
        state["selected_group_ids"] = selected_groups
        state["span_end"] = start + int(compressed_visual.shape[0])
        group_counts = torch.bincount(group_ids, minlength=num_groups)
        selected_group_sizes = group_counts[selected_groups]
        state["stages"].append(
            {
                "layer": int(layer_index),
                "tokens_in": int(end - start),
                "tokens_out": int(compressed_visual.shape[0]),
                "patch_tokens_in": int(patch_indices.numel()),
                "patch_tokens_out": target,
                "separator_tokens_in": int(separator_indices.numel()),
                "separator_tokens_out": int(retained_separator.numel()),
                "selected_groups": target,
                "intermediate_groups": intermediate_target,
                "selected_singleton_groups": int(
                    (selected_group_sizes == 1).sum().item()
                ),
                "selected_multitoken_groups": int(
                    (selected_group_sizes > 1).sum().item()
                ),
                "selected_group_size_mean": float(
                    selected_group_sizes.float().mean().item()
                ),
                "selected_group_size_max": int(selected_group_sizes.max().item()),
                "merge_alpha": self.merge_alpha,
                "stage1_group_selector": stage1_group_selector,
                "stage1_aggregation": stage1_aggregation,
                "grouping_mode": state["grouping_mode"],
                "three_d_grouping_used": 1,
                "stage1_group_score_mean": float(stage1_group_scores.mean().item()),
                "stage2_candidate_score": "counterfactual",
                "merge_norm_ratio_before_mean": float(
                    norm_ratio_before.mean().item()
                ),
                "mode": self.mode,
                **stage2_diagnostics,
                **score_diagnostics,
            }
        )
        return hidden_states, attention_mask_2d, position_ids, state, keep_indices

    def log(self, state: Optional[Dict]):
        path = _get_env("Q3DPRESS_DEBUG_PATH", "VIDEO3DLLM_GROUPCF_DEBUG_PATH", "")
        if not path or not state:
            return
        written = int(getattr(self.config, "_mm_pruner_groupcf_debug_written", 0))
        limit = int(
            _get_env("Q3DPRESS_DEBUG_LIMIT", "VIDEO3DLLM_GROUPCF_DEBUG_LIMIT", "32")
        )
        if written >= limit:
            return
        record = {
            "event": "q3dpress_inner_pruner",
            "sample_id": getattr(self.config, "_mm_pruner_vis_sample_id", None),
            "keep_ratio": self.keep_ratio,
            "mode": self.mode,
            "intermediate_keep_ratio": self.intermediate_keep_ratio,
            "spatial_sigma": self.spatial_sigma,
            "pruning_layer_zero_based": self.pruning_layer,
            "merge_alpha": self.merge_alpha,
            "separator_mode": self.separator_mode,
            "initial_visual_tokens": int(state["initial_visual_tokens"]),
            "final_visual_tokens": int(state["span_end"] - state["span_start"]),
            "initial_patch_tokens": int(state["initial_patch_tokens"]),
            "final_patch_tokens": int(state["visual_patch_mask"].sum().item()),
            "initial_separator_tokens": int(state["initial_separator_tokens"]),
            "final_separator_tokens": int((~state["visual_patch_mask"]).sum().item()),
            "group_count": int(state["group_count"]),
            "stages": state["stages"],
        }
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        setattr(self.config, "_mm_pruner_groupcf_debug_written", written + 1)
