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
"""Run cached, single-GPU validation on ScanQA or Scan2Cap with Q3DPress."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parent


def cache_path(directory: Path, scene: str) -> Path:
    settings = dict(
        video_id=scene,
        frame_sampling_strategy="uniform",
        force_sample=True,
        frames_upbound=32,
        strategy="center_crop",
        crop_size={"width": 384, "height": 384},
    )
    digest = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    return directory / (scene.replace("/", "__") + "__" + digest + ".pt")


def resolve_pretrained_ref(value: str) -> str:
    """Resolve existing local paths while leaving HuggingFace Hub repo IDs intact."""
    path = Path(value)
    if path.exists():
        return str(path.resolve())
    return value


def resolve_model_name(model_ref: str, explicit_name: Optional[str]) -> str:
    """Ensure LLaVA's model_name router selects LlavaQwen even if checkpoint dirs are renamed."""
    if explicit_name:
        return explicit_name
    name = Path(model_ref).name
    lower = name.lower()
    if "llava" in lower and "qwen" in lower:
        return name
    return "llava_qwen"


def encode_prompt(text, tokenizer, image_token, device):
    start, end = tokenizer.additional_special_tokens_ids
    newline = tokenizer("\n").input_ids
    ids = [start] + tokenizer("system").input_ids + newline
    ids += tokenizer("You are a helpful assistant.").input_ids + [end] + newline
    ids += tokenizer("<|im_start|>user").input_ids + newline
    for i, part in enumerate(text.split("<image>")):
        if i:
            ids += [image_token] + newline
        ids += tokenizer(part).input_ids
    ids += [end] + newline + tokenizer("<|im_start|>assistant").input_ids + newline
    return torch.tensor([ids], dtype=torch.long, device=device)


def read_scene(cache: Path, model):
    payload = torch.load(cache, map_location="cpu")
    images = payload["images"]
    coords = payload["world_coords"]
    if tuple(images.shape) != (32, 3, 384, 384) or tuple(coords.shape) != (32, 384, 384, 3):
        raise ValueError(f"Incompatible Uniform32 tensors in {cache}")
    frames = images.to(device=model.device, dtype=torch.float16)
    video = {
        "world_coords": coords.unsqueeze(0).to(device=model.device, dtype=torch.float16),
        "objects": payload["objects"].unsqueeze(0).to(device=model.device, dtype=torch.float16),
    }
    # SigLIP and the visual projector only see RGB frames. Query-conditioned
    # selection, fusion, pruning and text generation still run for each sample.
    video["projected_features"] = model.encode_images(frames)
    return frames.unsqueeze(0), video


def run(args):
    runtime_str = str(args.runtime.resolve())
    repo_str = str(REPO_ROOT)
    if runtime_str not in sys.path:
        sys.path.insert(0, runtime_str)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.model.builder import load_pretrained_model
    from llava.conversation import conv_templates
    from llava.utils import disable_torch_init
    from q3dpress.pruner import Q3DPressPruner

    rows = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.limit is not None:
        rows = rows[: args.limit]
    by_scene = defaultdict(list)
    for row in rows:
        by_scene[row["video"]].append(row)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question IDs")
    pending_paths = [
        cache_path(args.cache, scene)
        for scene in by_scene
        if any(args.task == "scanqa" or row["box_input"] is not None for row in by_scene[scene])
    ]
    missing = [p for p in pending_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} Uniform32 cache files, starting with {missing[0]}"
        )

    model_ref = resolve_pretrained_ref(args.model)
    vision_tower_ref = resolve_pretrained_ref(args.vision_tower)
    model_name = resolve_model_name(model_ref, args.model_name)

    config = dict(
        tie_word_embeddings=False,
        use_cache=True,
        vocab_size=151649,
        mm_vision_tower=vision_tower_ref,
        mm_video_encode_mode="batched",
        mm_pruner_inner_groupcf_enable=True,
        mm_pruner_inner_groupcf_mode="q3dpress",
        mm_pruner_inner_groupcf_keep_ratio=args.keep,
        mm_pruner_inner_groupcf_layer=args.layer,
        mm_pruner_inner_groupcf_intermediate_keep_ratio=args.intermediate_keep,
        mm_pruner_inner_groupcf_voxel_size=args.voxel_size,
        mm_pruner_inner_groupcf_merge_alpha=args.merge_alpha,
        mm_pruner_inner_groupcf_spatial_sigma=args.spatial_sigma,
        mm_pruner_inner_groupcf_separator_mode="all",
        mm_pruner_inner_cache_mode="source_exact",
    )
    disable_torch_init()
    tokenizer, model, _, _ = load_pretrained_model(
        model_ref, None, model_name, overwrite_config=config
    )
    model.eval()
    if not isinstance(model.get_model().groupcf_inner_pruner, Q3DPressPruner):
        raise RuntimeError("The prepared runtime did not load Q3DPressPruner.")
    predict(
        args,
        rows,
        by_scene,
        tokenizer,
        model,
        IMAGE_TOKEN_INDEX,
        conv_templates["qwen_1_5"].sep,
    )


@torch.inference_mode()
def predict(args, rows, by_scene, tokenizer, model, image_token, stop):
    target = max(1, min(6272, round(6272 * args.keep)))
    expected_intermediate = max(
        target, min(6272, round(6272 * args.intermediate_keep))
    )
    expected_counts = [6272, expected_intermediate, target, 448, 448]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    total = 0
    with args.output.open(mode, encoding="utf-8") as stream:
        for scene, questions in by_scene.items():
            frames = video = None
            for row in questions:
                prediction = ""
                counts = None
                box = row.get("box_input") if args.task == "scan2cap" else None
                if args.task == "scanqa" or box is not None:
                    if frames is None:
                        frames, video = read_scene(cache_path(args.cache, scene), model)
                    video["box_input"] = torch.tensor(
                        [box[:3]] if box is not None else [],
                        device=model.device,
                        dtype=torch.float16,
                    )
                    ids = encode_prompt(
                        row["conversations"][0]["value"],
                        tokenizer,
                        image_token,
                        device=model.device,
                    )
                    generated = model.generate(
                        ids,
                        images=frames,
                        modalities="video",
                        do_sample=False,
                        temperature=0.0,
                        top_p=None,
                        num_beams=1,
                        max_new_tokens=512,
                        use_cache=True,
                        video_dict=video,
                        scene_id=scene,
                    )
                    prediction = tokenizer.batch_decode(
                        generated, skip_special_tokens=True
                    )[0].strip()
                    if stop and prediction.endswith(stop):
                        prediction = prediction[: -len(stop)].strip()
                    counts = [
                        int(getattr(model.config, "_mm_pruner_inner_groupcf_last_" + k))
                        for k in [
                            "input_patch_tokens",
                            "intermediate_patch_tokens",
                            "output_patch_tokens",
                            "input_separator_tokens",
                            "output_separator_tokens",
                        ]
                    ]
                    if counts != expected_counts:
                        raise RuntimeError(
                            f"Unexpected compression counts for {row['id']}: "
                            f"{counts} (expected {expected_counts})"
                        )
                stream.write(
                    json.dumps(
                        dict(
                            sample_id=row["id"],
                            scene=scene,
                            pred_response=prediction,
                            token_counts=counts,
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                total += 1
                if total % 25 == 0:
                    stream.flush()
                    print(f"{args.task} {total}/{len(rows)}", flush=True)
            stream.flush()
    print(f"Completed {total} {args.task} predictions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["scanqa", "scan2cap"], required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local checkpoint directory or HuggingFace Hub repo ID.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional LLaVA model name override (auto-defaults to 'llava_qwen').",
    )
    parser.add_argument(
        "--vision-tower",
        type=str,
        required=True,
        help="Local SigLIP directory or HuggingFace Hub repo ID.",
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep", type=float, default=0.10)
    parser.add_argument("--intermediate-keep", type=float, default=0.25)
    parser.add_argument("--layer", type=int, default=2)
    parser.add_argument("--voxel-size", type=float, default=0.10)
    parser.add_argument("--merge-alpha", type=float, default=1.0)
    parser.add_argument("--spatial-sigma", type=float, default=0.40)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --output if it already exists.",
    )
    args = parser.parse_args()
    if not 0 < args.keep <= 1:
        parser.error("--keep must lie in (0, 1].")
    if not 0 < args.intermediate_keep <= 1:
        parser.error("--intermediate-keep must lie in (0, 1].")
    if args.voxel_size <= 0:
        parser.error("--voxel-size must be positive.")
    if not 0 <= args.merge_alpha <= 1:
        parser.error("--merge-alpha must lie in [0, 1].")
    if args.spatial_sigma <= 0:
        parser.error("--spatial-sigma must be positive.")
    run(args)
