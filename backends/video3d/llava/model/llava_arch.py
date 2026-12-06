#    Copyright 2023 Haotian Liu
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
#    Modified by the Q3DPress authors (2026) based on Video-3D-LLM to align 3D
#    world coordinates and voxel group IDs with visual tokens and support cached
#    visual projections.


from abc import ABC, abstractmethod

import math
import re
import time
import os
import torch
import torch.nn as nn
from .multimodal_encoder.builder import build_vision_tower
from .multimodal_resampler.builder import build_vision_resampler
from .multimodal_projector.builder import build_vision_projector

from llava.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

from llava.mm_utils import get_anyres_image_grid_shape
from llava.utils import rank0_print, rank_print

import random


def profile_cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_section(stats, name):
    class _ProfileSection:
        def __enter__(self_inner):
            profile_cuda_sync()
            self_inner.start = time.perf_counter()
            return self_inner

        def __exit__(self_inner, exc_type, exc, tb):
            profile_cuda_sync()
            stats[name] = stats.get(name, 0.0) + (time.perf_counter() - self_inner.start)

    return _ProfileSection()


class LlavaMetaModel:

    def __init__(self, config):
        super(LlavaMetaModel, self).__init__(config)

        if hasattr(config, "mm_vision_tower"):
            delay_load = getattr(config, "delay_load", False)
            self.vision_tower = build_vision_tower(config, delay_load=delay_load)
            self.vision_resampler = build_vision_resampler(config, vision_tower=self.vision_tower)
            self.mm_projector = build_vision_projector(config, vision_cfg=self.vision_tower.config)

            if "unpad" in getattr(config, "mm_patch_merge_type", ""):
                self.image_newline = nn.Parameter(torch.empty(config.hidden_size, dtype=self.dtype))
        
        if hasattr(self.config, 'world_position_embedding_type'):
            from llava.model.position_encoding import PositionEmbeddingSine3D, PositionEmbeddingMLP

            if "sample9" in self.config.world_position_embedding_type:
                n_points = 9
            elif "sample5" in self.config.world_position_embedding_type:
                n_points = 5
            elif "minmax" in self.config.world_position_embedding_type:
                n_points = 2
            else:
                n_points = 1
        
            if "mlp" in self.config.world_position_embedding_type:
                self.world_position_embedding = PositionEmbeddingMLP(config.hidden_size, n_points=n_points)
            elif "sin3d" in self.config.world_position_embedding_type:
                self.world_position_embedding = PositionEmbeddingSine3D(config.hidden_size, n_points=n_points)
            # elif "slp" in self.config.world_position_embedding_type:
            #     self.world_position_embedding = PositionEmbeddingSine3DMLP(config.hidden_size, n_points=n_points)
            

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if type(vision_tower) is list:
            vision_tower = vision_tower[0]
        return vision_tower


def unpad_image(tensor, original_size):
    """
    Unpads a PyTorch tensor of a padded and resized image.

    Args:
    tensor (torch.Tensor): The image tensor, assumed to be in CxHxW format.
    original_size (tuple): The original size of the image (height, width).

    Returns:
    torch.Tensor: The unpadded image tensor.
    """
    original_width, original_height = original_size
    current_height, current_width = tensor.shape[1:]

    # Compute aspect ratios
    original_aspect_ratio = original_width / original_height
    current_aspect_ratio = current_width / current_height

    # Determine padding size and direction
    if original_aspect_ratio > current_aspect_ratio:
        # Padding was added to the height
        scale_factor = current_width / original_width
        new_height = int(original_height * scale_factor)
        padding = (current_height - new_height) // 2
        unpadded_tensor = tensor[:, padding : current_height - padding, :]
    else:
        # Padding was added to the width
        scale_factor = current_height / original_height
        new_width = int(original_width * scale_factor)
        padding = (current_width - new_width) // 2
        unpadded_tensor = tensor[:, :, padding : current_width - padding]

    return unpadded_tensor


class LlavaMetaForCausalLM(ABC):

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def get_2dPool(self, image_feature, stride=2):
        height = width = self.get_vision_tower().num_patches_per_side
        num_frames, num_tokens, num_dim = image_feature.shape
        image_feature = image_feature.view(num_frames, height, width, -1)
        image_feature = image_feature.permute(0, 3, 1, 2).contiguous()
        # image_feature = nn.functional.max_pool2d(image_feature, self.config.mm_spatial_pool_stride)
        if self.config.mm_spatial_pool_mode == "average":
            image_feature = nn.functional.avg_pool2d(image_feature, stride)
        elif self.config.mm_spatial_pool_mode == "max":
            image_feature = nn.functional.max_pool2d(image_feature, stride)
        elif self.config.mm_spatial_pool_mode == "bilinear":
            height, width = image_feature.shape[2:]
            scaled_shape = [math.ceil(height / stride), math.ceil(width / stride)]
            image_feature = nn.functional.interpolate(image_feature, size=scaled_shape, mode='bilinear')

        else:
            raise ValueError(f"Unexpected mm_spatial_pool_mode: {self.config.mm_spatial_pool_mode}")
        image_feature = image_feature.permute(0, 2, 3, 1)
        image_feature = image_feature.view(num_frames, -1, num_dim)
        return image_feature


    def average_coordinate_in_patch(self, world_coords, patch_size=27):

        V, H, W, D = world_coords.size() # D = 3

        world_coords = world_coords.view(V, H, W, D)[:, :-6, :-6, :]    # [32, 378, 378, 3]
        world_coords = world_coords.permute(0, 3, 1, 2)   # [V, D, 378, 378]
        world_coords_avg = torch.nn.functional.avg_pool2d(world_coords, kernel_size=patch_size, stride=patch_size)  # [32, 3, 14,  14]
        patch_num = world_coords_avg.shape[-1]
        world_coords_avg = world_coords_avg.permute(0, 2, 3, 1)     # [32, 14, 14, 3]

        return world_coords_avg

    def minmax_coordinate_in_patch(self, world_coords, patch_size=27):

        V, H, W, D = world_coords.size() # D = 3

        world_coords = world_coords.view(V, H, W, D)[:, :-6, :-6, :]    # [32, 378, 378, 3]
        world_coords = world_coords.permute(0, 3, 1, 2)   # [V, D, 378, 378]

        world_coords_max = torch.nn.functional.max_pool2d(world_coords, kernel_size=patch_size, stride=patch_size)  # [32, 3, 14,  14]
        world_coords_max = world_coords_max.permute(0, 2, 3, 1)     # [32, 14, 14, 3]

        world_coords_min = - torch.nn.functional.max_pool2d(-world_coords, kernel_size=patch_size, stride=patch_size)  # [32, 3, 14,  14]
        world_coords_min = world_coords_min.permute(0, 2, 3, 1)     # [32, 14, 14, 3]
        world_coords = torch.stack([world_coords_min, world_coords_max], dim=3) # [32, 14, 14, 2, 3]

        return world_coords
    
    def sample_n_points(self, world_coords, n_points=9):

        V, H, W, D = world_coords.size() # D = 3
        world_coords = world_coords.view(V, H, W, D)[:, :-6, :-6, :] 
        world_coords = world_coords.view(-1, 14, 27, 14, 27, 3).permute(0, 1, 3, 2, 4, 5)
        if n_points == 9:
            world_coords_sample = world_coords[:, :, :, 4::9, 4::9, :].reshape(V, 14, 14, 9, 3)
        elif n_points == 5:
            world_coords_sample = world_coords[:, :, :, 4::9, 4::9, :].reshape(V, 14, 14, 9, 3)
            world_coords_sample = world_coords_sample[:, :, :, 0::2, :].reshape(V, 14, 14, 5, 3)
        elif n_points == 1:
            world_coords_sample = world_coords[:, :, :, 4::9, 4::9, :].reshape(V, 14, 14, 9, 3)
            world_coords_sample = world_coords_sample[:, :, :, 4, :].reshape(V, 14, 14, 3)
        else:
            raise NotImplementedError
        
        return world_coords_sample

    def discrete_coords(self, world_coords, xyz_min):

        # V, H, W, D = world_coords.size() # D = 3
        # world_coords_discrete = (world_coords.view(-1, 3) - xyz_min.view(1, 3)) / self.config.voxel_size

        min_xyz_range = torch.tensor(self.config.min_xyz_range).to(world_coords.device)
        max_xyz_range = torch.tensor(self.config.max_xyz_range).to(world_coords.device)

        world_coords = torch.maximum(world_coords, min_xyz_range)
        world_coords = torch.minimum(world_coords, max_xyz_range)
        world_coords_discrete = (world_coords - min_xyz_range) / self.config.voxel_size
        world_coords_discrete = world_coords_discrete.round()

        return world_coords_discrete.detach()


    def encode_images(self, images, **kwargs):
        if isinstance(images, (list, tuple)):
            images = torch.cat(images, dim=0)
        return self.get_model().mm_projector(self.get_vision_tower()(images))

    def add_token_per_grid(self, image_feature):
        resize_h = int(math.sqrt(image_feature.shape[1]))
        num_frames = image_feature.shape[0]
        feature_dim = image_feature.shape[-1]

        image_feature = image_feature.view(num_frames, 1, resize_h, resize_h, -1)
        image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
        image_feature = image_feature.flatten(1, 2).flatten(2, 3)
        image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
        if getattr(self.config, "add_faster_video", False):
            # import pdb; pdb.set_trace()
            # (3584, 832, 14) -> (3584, 64, 13, 14)
            image_feature = image_feature.view(feature_dim, num_frames,resize_h, -1)
            #  (3584, 64, 13, 14) -> (64, 13, 14, 3584)
            image_feature = image_feature.permute(1, 2, 3, 0).contiguous()
            # (64, 13, 14, 3584) -> (64, 13*14, 3584)
            image_feature = image_feature.flatten(1, 2)
            # import pdb; pdb.set_trace()
            return image_feature
        # import pdb; pdb.set_trace()
        image_feature = image_feature.flatten(1, 2).transpose(0, 1)
        return image_feature

    def add_token_per_frame(self, image_feature):
        image_feature = image_feature.permute(2, 0, 1).contiguous()
        image_feature =  torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
        image_feature = image_feature.permute(1, 2, 0).contiguous()
        return image_feature

    def prepare_inputs_labels_for_multimodal(
        self, 
        input_ids, 
        position_ids, 
        attention_mask, 
        past_key_values, 
        labels, 
        images, 
        modalities=["image"], 
        image_sizes=None, 
        video_dict=None,
        use_object_proposals: bool = False,
        profile_stats=None,
        scene_id=None,
    ):
        

        object_boxes = None
        if profile_stats is not None:
            profile_stats.setdefault("encoder_execution_mode", 1.0)
        if use_object_proposals:
            object_boxes = video_dict["objects"][0]
            object_boxes_center = object_boxes[:, :3]
            object_features = []
            obj_num = len(object_boxes)

            object_patch = []
            # ignore the batch dimension here
            world_coords = video_dict["world_coords"][0]

            with profile_section(profile_stats, "encoder_object_proposals") if profile_stats is not None else torch.no_grad():
                for l in range(obj_num):
                    box = object_boxes[l]
                    min_xyz = box[:3] - box[3:] / 2
                    max_xyz = box[:3] + box[3:] / 2
                    
                    if world_coords.ndim == 4 and world_coords.shape[1:3] == (14, 14):
                        # Patch-level coordinate cache fallback (14x14 grid): keep
                        # object-proposal pooling working when dense pixel coordinates
                        # are not stored in the cache.
                        patch_mask = torch.all((min_xyz <= world_coords) & (world_coords <= max_xyz), dim=-1)
                        if "patch27" in self.config.object_feature_type:
                            cur_object_patch = patch_mask
                        elif "patch14" in self.config.object_feature_type:
                            cur_object_patch = torch.nn.functional.interpolate(
                                patch_mask.float().unsqueeze(1), size=(27, 27), mode="nearest"
                            ).squeeze(1).bool()
                        else:
                            raise NotImplementedError
                        if profile_stats is not None:
                            profile_stats["encoder_object_proposals_patchcoord_fallback"] = 1.0
                        object_patch.append(cur_object_patch)
                    elif "patch27" in self.config.object_feature_type:
                        world_coords_new = world_coords[:, :378, :378, :].reshape(-1, 14, 27, 14, 27, 3).transpose(2, 3).flatten(3, 4)  # [32, 14, 14, 27*27, 3]
                        cur_object_patch = torch.all((min_xyz <= world_coords_new) & (world_coords_new <= max_xyz), dim=-1)     # [32, 14, 14, 27*27]
                        cur_object_patch = cur_object_patch.sum(dim=3) >= int(27 * 27 * 0.25)
                        object_patch.append(cur_object_patch)
                    elif "patch14" in self.config.object_feature_type:
                        world_coords_new = world_coords[:, :378, :378, :].reshape(-1, 27, 14, 27, 14, 3).transpose(2, 3).flatten(3, 4)  # [32, 14, 14, 27*27]
                        cur_object_patch = torch.all((min_xyz <= world_coords_new) & (world_coords_new <= max_xyz), dim=-1)
                        cur_object_patch = cur_object_patch.sum(dim=3) >= int(14 * 14 * 0.5)
                        object_patch.append(cur_object_patch)
                    else:
                        raise NotImplementedError
        
        
        use_mrope_position_embedding = False
        use_sin3d_pe = False
        use_mlp_pe = False
        use_discrete_world_coords = False
        if hasattr(self.config, 'world_position_embedding_type') and past_key_values is None:
            with profile_section(profile_stats, "encoder_world_position_prep") if profile_stats is not None else torch.no_grad():
                B = input_ids.shape[0]
                world_coords_dense = video_dict['world_coords']
                world_coords = world_coords_dense
                xyz_min = world_coords.view(B, -1, 3).min(dim=1)[0]

                if len(video_dict['box_input']):
                    box_input = video_dict['box_input']     # [1, 3]
                else:
                    box_input = None

                n_points = 1
                if 'avg' in self.config.world_position_embedding_type:
                    world_coords = [self.average_coordinate_in_patch(coords) for coords in world_coords]
                elif "sample9" in self.config.world_position_embedding_type:
                    world_coords = [self.sample_n_points(coords, n_points=9) for coords in world_coords]
                    n_points = 9
                elif "sample5" in self.config.world_position_embedding_type:
                    world_coords = [self.sample_n_points(coords, n_points=5) for coords in world_coords]
                    n_points = 5
                elif "sample1" in self.config.world_position_embedding_type:
                    world_coords = [self.sample_n_points(coords, n_points=1) for coords in world_coords]
                elif "minmax" in self.config.world_position_embedding_type:
                    world_coords = [self.minmax_coordinate_in_patch(coords) for coords in world_coords]
                    n_points = 2

                if n_points > 1:
                    if box_input is not None:
                        box_input = box_input[:, None, :].repeat(1, n_points, 1)
                    if object_boxes is not None:
                        object_boxes_center = object_boxes_center[:, None, :].repeat(1, n_points, 1)

                use_discrete_world_coords = "discrete" in self.config.world_position_embedding_type

                if use_discrete_world_coords or use_mrope_position_embedding:
                    world_coords_discrete = [self.discrete_coords(coords, xyz_min[i]) for i, coords in enumerate(world_coords)]
                    if box_input is not None:
                        box_input = self.discrete_coords(box_input, None)
                    if object_boxes is not None:
                        object_boxes_center = self.discrete_coords(object_boxes_center, None)

                if 'mrope' in self.config.world_position_embedding_type:
                    use_mrope_position_embedding = True
                
                if "sin3d" in self.config.world_position_embedding_type:
                    use_sin3d_pe = True
                
                if "mlp" in self.config.world_position_embedding_type:
                    use_mlp_pe = True


        vision_tower = self.get_vision_tower()
        # rank_print(modalities)
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            return input_ids, position_ids, attention_mask, past_key_values, None, labels, None, None

        if isinstance(modalities, str):
            modalities = [modalities]

        # import pdb; pdb.set_trace()
        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]

            video_idx_in_batch = []
            for _ in range(len(modalities)):
                if modalities[_] == "video":
                    video_idx_in_batch.append(_)

            images_list = []
            for image in images:
                if image.ndim == 4:
                    images_list.append(image)
                else:
                    images_list.append(image.unsqueeze(0))

            split_sizes = [image.shape[0] for image in images_list]
            world_coords_encode = video_dict['world_coords'] if video_dict is not None and 'world_coords' in video_dict else None
            encoded_image_features = video_dict.get("projected_features") if video_dict is not None else None
            if encoded_image_features is None:
                encoded_image_features = self.encode_images(images_list)

            # image_features,all_faster_video_features = self.encode_multimodals(concat_images, video_idx_in_batch, split_sizes)

            # This is a list, each element is [num_images, patch * patch, dim]
            # rank_print(f"Concat images : {concat_images.shape}")
            if torch.is_tensor(encoded_image_features):
                encoded_image_features = torch.split(encoded_image_features, split_sizes)
            with profile_section(profile_stats, "encoder_spatial_pool_and_project") if profile_stats is not None else torch.no_grad():
                image_features = []
                for idx, image_feat in enumerate(encoded_image_features):
                    if idx in video_idx_in_batch:
                        image_features.append(self.get_2dPool(image_feat))
                    else:
                        image_features.append(image_feat)
            # image_features = self.encode_multimodals(concat_images, video_idx_in_batch, split_sizes)
            # rank_print(f"Encoded image feats : {[x.shape for x in image_features]}")
            # image_features = torch.split(image_features, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
            image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
            mm_newline_position = getattr(self.config, "mm_newline_position", "one_token")

            if use_object_proposals:
                with profile_section(profile_stats, "encoder_object_feature_pooling") if profile_stats is not None else torch.no_grad():
                    object_features = []
                    valid_obj_num = 0
                    for l in range(obj_num):
                        if "patch27" in self.config.object_feature_type:
                            cur_object_features = image_features[0][object_patch[l].view(-1, 196)]
                        elif "patch14" in self.config.object_feature_type:
                            cur_object_features = encoded_image_features[0][object_patch[l].view(-1, 729)]
                        else:
                            raise NotImplementedError

                        if len(cur_object_features) == 0:
                            cur_object_features = torch.zeros(image_features[0].shape[-1]).to(image_features[0].device)
                        else:
                            cur_object_features = cur_object_features.mean(dim=0)
                            valid_obj_num += 1
                        object_features.append(cur_object_features)
                    object_features = torch.stack(object_features)
                    if use_mlp_pe or use_sin3d_pe:
                        box_center_features = self.get_model().world_position_embedding(object_boxes_center.unsqueeze(0)).squeeze(0)      
                        object_features += box_center_features
            else:
                object_features =  None

            

            if use_sin3d_pe or use_mlp_pe:
                with profile_section(profile_stats, "encoder_world_position_fusion") if profile_stats is not None else torch.no_grad():
                    new_image_features = []
                    for idx, image_feat in enumerate(image_features):
                        if use_discrete_world_coords:
                            coords = world_coords_discrete[idx].flatten(1, 2)
                        else:
                            coords = world_coords[idx].flatten(1, 2)
                            

                        pos_embed = self.get_model().world_position_embedding(coords.detach()).to(dtype=image_feat.dtype, device=image_feat.device)
                        image_feat = image_feat + pos_embed
                        new_image_features.append(image_feat)
                    image_features = new_image_features

            if mm_patch_merge_type == "flat":
                with profile_section(profile_stats, "encoder_patch_merge") if profile_stats is not None else torch.no_grad():
                    image_features = [x.flatten(0, 1) for x in image_features]
                    image_feature_patch_masks = [
                        torch.ones(
                            int(feat.shape[0]), device=feat.device, dtype=torch.bool
                        )
                        for feat in image_features
                    ]
                    if profile_stats is not None:
                        profile_stats["encoder_patch_merge_output_tokens"] = sum(int(feat.shape[0]) for feat in image_features)

            elif mm_patch_merge_type.startswith("spatial"):
                with profile_section(profile_stats, "encoder_patch_merge") if profile_stats is not None else torch.no_grad():
                    new_image_features = []
                    new_image_feature_patch_masks = []
                    for image_idx, image_feature in enumerate(image_features):
                        # FIXME: now assume the image is square, and split to 2x2 patches
                        # num_patches = h * w, where h = w = sqrt(num_patches)
                        # currently image_feature is a tensor of shape (4, num_patches, hidden_size)
                        # we want to first unflatten it to (2, 2, h, w, hidden_size)
                        # rank0_print("At least we are reaching here")
                        # import pdb; pdb.set_trace()
                        if image_idx in video_idx_in_batch:  # video operations
                            # rank0_print("Video")
                            if mm_newline_position == "grid":
                                # Grid-wise
                                num_frames = int(image_feature.shape[0])
                                grid_width = int(math.sqrt(image_feature.shape[1]))
                                image_feature = self.add_token_per_grid(image_feature)
                                if getattr(self.config, "add_faster_video", False):
                                    faster_video_feature = self.add_token_per_grid(all_faster_video_features[image_idx])
                                    # Add a token for each frame
                                    concat_slow_fater_token = []
                                    # import pdb; pdb.set_trace()
                                    for _ in range(image_feature.shape[0]):
                                        if _ % self.config.faster_token_stride == 0:
                                            concat_slow_fater_token.append(torch.cat((image_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                        else:
                                            concat_slow_fater_token.append(torch.cat((faster_video_feature[_], self.model.faster_token[None].to(image_feature.device)), dim=0))
                                    # import pdb; pdb.set_trace()
                                    image_feature = torch.cat(concat_slow_fater_token)

                                    # print("!!!!!!!!!!!!")
                            
                                new_image_features.append(image_feature)
                                patch_mask = torch.ones(
                                    (num_frames, grid_width, grid_width + 1),
                                    device=image_feature.device,
                                    dtype=torch.bool,
                                )
                                patch_mask[:, :, -1] = False
                                new_image_feature_patch_masks.append(
                                    patch_mask.reshape(-1)
                                )
                            elif mm_newline_position == "frame":
                                # Frame-wise
                                image_feature = self.add_token_per_frame(image_feature)

                                new_image_features.append(image_feature.flatten(0, 1))
                                
                            elif mm_newline_position == "one_token":
                                # one-token
                                image_feature = image_feature.flatten(0, 1)
                                if 'unpad' in mm_patch_merge_type:
                                    image_feature = torch.cat((
                                        image_feature,
                                        self.model.image_newline[None].to(image_feature.device)
                                    ), dim=0)
                                new_image_features.append(image_feature)      
                            elif mm_newline_position == "no_token":
                                new_image_features.append(image_feature.flatten(0, 1))
                            else:
                                raise ValueError(f"Unexpected mm_newline_position: {mm_newline_position}")
                        elif image_feature.shape[0] > 1:  # multi patches and multi images operations
                            # rank0_print("Single-images")
                            base_image_feature = image_feature[0]
                            image_feature = image_feature[1:]
                            height = width = self.get_vision_tower().num_patches_per_side
                            assert height * width == base_image_feature.shape[0]

                            if "anyres_max" in image_aspect_ratio:
                                matched_anyres_max_num_patches = re.match(r"anyres_max_(\d+)", image_aspect_ratio)
                                if matched_anyres_max_num_patches:
                                    max_num_patches = int(matched_anyres_max_num_patches.group(1))

                            if image_aspect_ratio == "anyres" or "anyres_max" in image_aspect_ratio:
                                if hasattr(self.get_vision_tower(), "image_size"):
                                    vision_tower_image_size = self.get_vision_tower().image_size
                                else:
                                    raise ValueError("vision_tower_image_size is not found in the vision tower.")
                                try:
                                    num_patch_width, num_patch_height = get_anyres_image_grid_shape(image_sizes[image_idx], self.config.image_grid_pinpoints, vision_tower_image_size)
                                except Exception as e:
                                    rank0_print(f"Error: {e}")
                                    num_patch_width, num_patch_height = 2, 2
                                image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                            else:
                                image_feature = image_feature.view(2, 2, height, width, -1)

                            if "maxpool2x2" in mm_patch_merge_type:
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = nn.functional.max_pool2d(image_feature, 2)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            elif "unpad" in mm_patch_merge_type and "anyres_max" in image_aspect_ratio and matched_anyres_max_num_patches:
                                unit = image_feature.shape[2]
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = unpad_image(image_feature, image_sizes[image_idx])
                                c, h, w = image_feature.shape
                                times = math.sqrt(h * w / (max_num_patches * unit**2))
                                if times > 1.1:
                                    image_feature = image_feature[None]
                                    image_feature = nn.functional.interpolate(image_feature, [int(h // times), int(w // times)], mode="bilinear")[0]
                                image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            elif "unpad" in mm_patch_merge_type:
                                image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                                image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                                image_feature = unpad_image(image_feature, image_sizes[image_idx])
                                image_feature = torch.cat((image_feature, self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device)), dim=-1)
                                image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                            else:
                                image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                                image_feature = image_feature.flatten(0, 3)
                            if "nobase" in mm_patch_merge_type:
                                pass
                            else:
                                image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                            new_image_features.append(image_feature)
                        else:  # single image operations
                            image_feature = image_feature[0]
                            if "unpad" in mm_patch_merge_type:
                                image_feature = torch.cat((image_feature, self.model.image_newline[None]), dim=0)

                            new_image_features.append(image_feature)
                    image_features = new_image_features
                    if len(new_image_feature_patch_masks) == len(image_features):
                        image_feature_patch_masks = new_image_feature_patch_masks
                    else:
                        image_feature_patch_masks = [
                            torch.ones(
                                int(feat.shape[0]),
                                device=feat.device,
                                dtype=torch.bool,
                            )
                            for feat in image_features
                        ]
                    if profile_stats is not None:
                        profile_stats["encoder_patch_merge_output_tokens"] = sum(int(feat.shape[0]) for feat in image_features)
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images, world_coords=video_dict['world_coords'] if video_dict is not None and 'world_coords' in video_dict else None)

        image_feature_groupcf_ids = []
        image_feature_groupcf_world_coords = []
        if bool(getattr(self.config, "mm_pruner_inner_groupcf_enable", False)):
            voxel_size = float(
                getattr(self.config, "mm_pruner_inner_groupcf_voxel_size", 0.1)
            )
            if voxel_size <= 0.0:
                raise ValueError("Inner GroupCF voxel size must be positive")
            if "world_coords" not in locals() or world_coords is None:
                raise ValueError("Inner GroupCF requires average patch world coordinates")
            coordinate_stream = (
                list(world_coords)
                if torch.is_tensor(world_coords)
                else world_coords
            )
            if len(coordinate_stream) != len(image_features):
                raise ValueError(
                    "Inner GroupCF coordinate and visual-feature streams disagree"
                )
            if (
                "image_feature_patch_masks" not in locals()
                or len(image_feature_patch_masks) != len(image_features)
            ):
                raise ValueError("Inner GroupCF requires visual patch masks")
            for feature_index, patch_mask in enumerate(image_feature_patch_masks):
                coords = coordinate_stream[feature_index]
                if not torch.is_tensor(coords) or coords.ndim != 4 or coords.shape[-1] != 3:
                    raise ValueError(
                        "Inner GroupCF requires [frames, 14, 14, 3] average coordinates"
                    )
                patch_coords = coords.reshape(-1, 3).float()
                if not bool(torch.isfinite(patch_coords).all().item()):
                    raise ValueError("Inner GroupCF coordinates contain non-finite values")
                expected_patches = int(patch_mask.sum().item())
                if int(patch_coords.shape[0]) != expected_patches:
                    raise ValueError(
                        "Inner GroupCF coordinates do not align with true visual patches: "
                        f"{patch_coords.shape[0]} vs {expected_patches}"
                    )
                voxel_coords = torch.floor(patch_coords / voxel_size).to(torch.int64)
                _, group_ids = torch.unique(
                    voxel_coords,
                    dim=0,
                    sorted=True,
                    return_inverse=True,
                )
                image_feature_groupcf_ids.append(group_ids.detach().cpu())
                image_feature_groupcf_world_coords.append(patch_coords.detach().cpu())

        # TODO: image start / end is not implemented here to support pretraining.
        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError
        # rank_print(f"Total images : {len(image_features)}")

        # Let's just add dummy tensors if they do not exist,
        # it is a headache to deal with None all the time.
        # But it is not ideal, and if you have a better idea,
        # please open an issue / submit a PR, thanks.
        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # remove the padding using attention_mask -- FIXME
        _input_ids = input_ids
        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        new_world_coords = []
        visual_spans = []
        visual_patch_masks = []
        inner_groupcf_group_ids = []
        if (
            "image_feature_patch_masks" not in locals()
            or len(image_feature_patch_masks) != len(image_features)
        ):
            image_feature_patch_masks = [
                torch.ones(int(feat.shape[0]), device=feat.device, dtype=torch.bool)
                for feat in image_features
            ]
        cur_image_idx = 0
        # rank_print("Inserting Images embedding")
        for batch_idx, cur_input_ids in enumerate(input_ids):
            num_images = (cur_input_ids == IMAGE_TOKEN_INDEX).sum()
            # rank0_print(num_images)
            if num_images == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                continue

            image_token_indices = [-1] + torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0].tolist() + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(image_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[image_token_indices[i] + 1 : image_token_indices[i + 1]])
                cur_labels_noim.append(cur_labels[image_token_indices[i] + 1 : image_token_indices[i + 1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]

            cat_cur_input_ids_noim = torch.cat(cur_input_ids_noim)
            cur_input_embeds = self.get_model().embed_tokens(cat_cur_input_ids_noim)

            # Add input coord PE
            if hasattr(self.config, "coord_token_ids") and (use_sin3d_pe or use_mlp_pe):
                query_coord_tokens = (cat_cur_input_ids_noim == self.config.coord_token_ids[0])
                if query_coord_tokens.sum() != 0:
                    cur_input_embeds[query_coord_tokens] += self.get_model().world_position_embedding(box_input.unsqueeze(0).detach())[:, 0]

            
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []
            cur_new_world_coords = []
            cur_pos_index = 0
            for i in range(num_images + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if use_mrope_position_embedding:
                    cur_new_world_coords.append(
                        torch.arange(cur_pos_index, cur_pos_index + len(cur_input_embeds_no_im[i])).to(cur_input_embeds_no_im[i].device).unsqueeze(1).repeat(1, 3)
                    )
                    cur_pos_index += len(cur_input_embeds_no_im[i])
                if i < num_images:
                    try:
                        cur_image_features = image_features[cur_image_idx]
                        cur_visual_patch_mask = image_feature_patch_masks[cur_image_idx]
                        cur_groupcf_group_ids = (
                            image_feature_groupcf_ids[cur_image_idx]
                            if image_feature_groupcf_ids
                            else None
                        )
                        cur_groupcf_world_coords = (
                            image_feature_groupcf_world_coords[cur_image_idx]
                            if image_feature_groupcf_world_coords
                            else None
                        )
                    except IndexError:
                        cur_image_features = image_features[cur_image_idx - 1]
                        cur_visual_patch_mask = image_feature_patch_masks[cur_image_idx - 1]
                        cur_groupcf_group_ids = (
                            image_feature_groupcf_ids[cur_image_idx - 1]
                            if image_feature_groupcf_ids
                            else None
                        )
                        cur_groupcf_world_coords = (
                            image_feature_groupcf_world_coords[cur_image_idx - 1]
                            if image_feature_groupcf_world_coords
                            else None
                        )
                    
                    if use_mrope_position_embedding:
                        coords = world_coords_discrete[batch_idx]
                        V, H, W, D = coords.shape
                        new_coords = torch.zeros(V*H*(W+1), 3).to(cur_input_embeds_no_im[i].device).view(V, H, W+1, 3)
                        new_coords[:, :, :W, :] = coords
                        new_coords = new_coords.view(-1, 3)
                        cur_pos_index += V * H * (W + 1)
                        cur_new_world_coords.append(new_coords)


                    cur_image_idx += 1
                    span_start = sum(int(item.shape[0]) for item in cur_new_input_embeds)
                    cur_new_input_embeds.append(cur_image_features)
                    cur_new_labels.append(torch.full((cur_image_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))
                    span_end = span_start + int(cur_image_features.shape[0])
                    visual_spans.append(
                        (batch_idx, span_start, span_end)
                    )
                    visual_patch_masks.append(
                        (batch_idx, span_start, span_end, cur_visual_patch_mask)
                    )
                    if cur_groupcf_group_ids is not None:
                        inner_groupcf_group_ids.append(
                            (
                                batch_idx,
                                span_start,
                                span_end,
                                cur_visual_patch_mask,
                                cur_groupcf_group_ids,
                                cur_groupcf_world_coords,
                            )
                        )

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]

            # import pdb; pdb.set_trace()
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

            if use_mrope_position_embedding:
                cur_new_world_coords = torch.cat(cur_new_world_coords, dim=0)
                new_world_coords.append(cur_new_world_coords)

        # Truncate sequences to max length as image embeddings can make the sequence longer
        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        # rank_print("Finishing Inserting")

        new_input_embeds = [x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
        new_labels = [x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]
        # TODO: Hard code for control loss spike
        # if tokenizer_model_max_length is not None:
        #     new_input_embeds = [x[:4096] if modality != "video" else x[:tokenizer_model_max_length] for x, modality in zip(new_input_embeds, modalities)]
        #     new_labels = [x[:4096] if modality != "video" else x[:tokenizer_model_max_length] for x, modality in zip(new_labels, modalities)]

        # Combine them
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)
        unpadded_lengths = [int(x.shape[0]) for x in new_input_embeds]

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)
        mrope_position_ids = torch.zeros((batch_size, max_len, 3), dtype=position_ids.dtype, device=position_ids.device)
        # rank0_print("Prepare pos id")

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(torch.cat((torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device), cur_new_embed), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    if use_mrope_position_embedding:
                        mrope_position_ids[i, -cur_len:, :] = new_world_coords[i][-cur_len:, :]

            else:
                new_input_embeds_padded.append(torch.cat((cur_new_embed, torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device)), dim=0))
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
                    if use_mrope_position_embedding:
                        mrope_position_ids[i, :cur_len, :] = new_world_coords[i][:cur_len, :]

        # mrope_position_ids = mrope_position_ids.permute(2, 0, 1)
        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)
        # rank0_print("tokenizer padding")

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None
        if getattr(self.config, "use_pos_skipping", False) and self.training:
            position_ids = torch.arange(new_input_embeds.size(1), device=new_input_embeds.device).unsqueeze(0).to(new_input_embeds.device)
            split_position = random.randint(0, new_input_embeds.size(1))
            left_add = random.randint(0, self.config.pos_skipping_range)
            right_add = random.randint(left_add, self.config.pos_skipping_range)
            position_ids[:, :split_position] += left_add
            position_ids[:, split_position:] += right_add
        
        if use_mrope_position_embedding:
            position_ids = mrope_position_ids

        padding_side = getattr(self.config, "tokenizer_padding_side", "right")
        adjusted_visual_spans = []
        for batch_idx, span_start, span_end in visual_spans:
            cur_len = unpadded_lengths[int(batch_idx)]
            clipped_start = min(int(span_start), cur_len)
            clipped_end = min(int(span_end), cur_len)
            if clipped_end <= clipped_start:
                continue
            shift = max_len - cur_len if padding_side == "left" else 0
            adjusted_visual_spans.append(
                (
                    int(batch_idx),
                    clipped_start + shift,
                    clipped_end + shift,
                )
            )
        self.config._mm_pruner_llm_merge_visual_spans = adjusted_visual_spans
        adjusted_visual_patch_masks = []
        for batch_idx, span_start, span_end, patch_mask in visual_patch_masks:
            cur_len = unpadded_lengths[int(batch_idx)]
            clipped_start = min(int(span_start), cur_len)
            clipped_end = min(int(span_end), cur_len)
            if clipped_end <= clipped_start:
                continue
            clipped_mask = patch_mask[: clipped_end - clipped_start]
            adjusted_visual_patch_masks.append(clipped_mask)
        self.config._mm_pruner_llm_merge_visual_patch_masks = adjusted_visual_patch_masks
        adjusted_groupcf_group_ids = []
        adjusted_groupcf_world_coords = []
        for (
            batch_idx,
            span_start,
            span_end,
            patch_mask,
            group_ids,
            groupcf_world_coords,
        ) in inner_groupcf_group_ids:
            cur_len = unpadded_lengths[int(batch_idx)]
            clipped_start = min(int(span_start), cur_len)
            clipped_end = min(int(span_end), cur_len)
            if clipped_end <= clipped_start:
                continue
            clipped_mask = patch_mask[: clipped_end - clipped_start]
            clipped_patch_count = int(clipped_mask.sum().item())
            adjusted_groupcf_group_ids.append(group_ids[:clipped_patch_count])
            adjusted_groupcf_world_coords.append(
                groupcf_world_coords[:clipped_patch_count]
            )
        self.config._mm_pruner_inner_groupcf_group_ids = adjusted_groupcf_group_ids
        self.config._mm_pruner_inner_groupcf_world_coords = (
            adjusted_groupcf_world_coords
        )

        # import pdb; pdb.set_trace()
        # rank0_print("Finish preparing")
        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels, object_features, object_boxes

    def initialize_vision_tokenizer(self, model_args, tokenizer):
        if model_args.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if model_args.mm_use_im_start_end:
            num_new_tokens = tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
                output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

                input_embeddings[-num_new_tokens:] = input_embeddings_avg
                output_embeddings[-num_new_tokens:] = output_embeddings_avg

            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            if model_args.pretrain_mm_mlp_adapter:
                mm_projector_weights = torch.load(model_args.pretrain_mm_mlp_adapter, map_location="cpu")
                embed_tokens_weight = mm_projector_weights["model.embed_tokens.weight"]
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(f"Unexpected embed_tokens_weight shape. Pretrained: {embed_tokens_weight.shape}. Current: {input_embeddings.shape}. Numer of new tokens: {num_new_tokens}.")
        elif model_args.mm_use_im_patch_token:
            if model_args.tune_mm_mlp_adapter:
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
