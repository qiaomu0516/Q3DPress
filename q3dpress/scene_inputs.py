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
"""Uniform32 RGB-D scene input preprocessing for Video-3D-LLM validation."""

import os
from pathlib import Path
import tempfile


def make_video_processor(data: Path):
    from llava.video_utils import VideoProcessor

    root = data.resolve(strict=True)
    kwargs = dict(
        video_folder=str(root),
        annotation_dir=str(root / "embodiedscan"),
        frame_sampling_strategy="uniform",
    )
    # The pinned constructor reads box metadata via cwd/data. Subsequent frame
    # and pose reads use its absolute video_folder. Scope this shim to startup.
    if Path("data").resolve() == root:
        return VideoProcessor(**kwargs)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as temporary:
        (Path(temporary) / "data").symlink_to(root, target_is_directory=True)
        try:
            os.chdir(temporary)
            return VideoProcessor(**kwargs)
        finally:
            os.chdir(previous)


def preprocess_scene(processor, image_processor, scene: str):
    return processor.process_3d_video(
        scene,
        image_processor,
        force_sample=True,
        frames_upbound=32,
        strategy="center_crop",
    )
