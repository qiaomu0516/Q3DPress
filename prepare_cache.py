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
"""Build Uniform32 RGB and 3D geometry caches for a processed validation file."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluate import cache_path  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("runtime", "data", "questions", "cache"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()

    runtime_str = str(args.runtime.resolve())
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)
    from llava.video_utils import VideoProcessor
    from llava.model.multimodal_encoder.siglip_encoder import SigLipImageProcessor

    root = args.data.resolve()
    destination = args.cache.resolve()
    scenes = sorted(
        {r["video"] for r in json.loads(args.questions.read_text(encoding="utf-8"))}
    )
    destination.mkdir(parents=True, exist_ok=True)
    processor = SigLipImageProcessor()
    # Upstream also reads data/metadata relative to the working directory.
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "data").symlink_to(root, target_is_directory=True)
        try:
            os.chdir(work)
            geometry = VideoProcessor(
                video_folder=str(root),
                annotation_dir=str(root / "embodiedscan"),
                frame_sampling_strategy="uniform",
            )
            for scene in scenes:
                output = cache_path(destination, scene)
                if output.is_file():
                    continue
                payload = geometry.process_3d_video(
                    scene,
                    processor,
                    force_sample=True,
                    frames_upbound=32,
                    strategy="center_crop",
                )
                with tempfile.NamedTemporaryFile(dir=destination, delete=False) as tmp:
                    temp = Path(tmp.name)
                try:
                    torch.save(payload, temp)
                    os.replace(temp, output)
                finally:
                    temp.unlink(missing_ok=True)
                print(scene, output, flush=True)
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main()
