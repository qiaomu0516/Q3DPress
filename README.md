<div align="center">

# Q3DPress: From Tokens to Physical Evidence
### Query-Aware Visual Compression for Efficient 3D-VLMs

**Accepted to AAAI 2027**

[Mu Qiao](https://github.com/qiaomu0516)<sup>\*</sup>,
Jie Yin<sup>\*</sup>,
Yunzhi Zhuge<sup>†</sup>,
Lu Zhang,
Huchuan Lu

Dalian University of Technology

<sup>\*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author

<p>
  <a href="https://qiaomu0516.github.io/Q3DPress/">
    <img src="https://img.shields.io/badge/Project%20Page-Q3DPress-2b5ce6?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page">
  </a>
  <img src="https://img.shields.io/badge/Paper-arXiv%20Coming%20Soon-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv Paper Coming Soon">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-2c3647?style=for-the-badge" alt="Apache 2.0 License">
  </a>
  <img src="https://img.shields.io/badge/Venue-AAAI%202027-e8833a?style=for-the-badge" alt="AAAI 2027">
</p>

</div>

---

## Highlights

Multi-view 3D vision-language models (3D-VLMs) represent scenes with long visual token sequences (`6,272` tokens for 32 views), incurring heavy inference overhead. **Q3DPress** is a **training-free, two-stage** visual compression framework that shifts the compression unit from isolated visual tokens to **query-aware physical evidence**:

- **Stage I — Query-Aware Group Selection (QGS):** Groups spatially aligned multi-view observations into `0.10 m` 3D voxels and estimates each group's query-conditioned necessity via a **closed-form counterfactual removal score** in a single decoder forward pass.
- **Stage I — Anchored Group Fusion (AGF):** Consolidates complementary observations within each selected group into one norm-preserved evidence token anchored to an observed token position.
- **Stage II — Spatial-Aware Redundancy Pruning (SRP):** Removes inter-group redundancy by combining semantic similarity, query-aware necessity, and 3D Euclidean distance (`σ = 0.4 m`), keeping spatially distinct yet semantically similar objects intact.

<p align="center">
  <img src="assets/architecture.png" alt="Q3DPress architecture: Query-Aware Group Selection (QGS), Anchored Group Fusion (AGF), and Spatial-Aware Redundancy Pruning (SRP)" width="100%">
</p>

| Visual Tokens (32 frames) | LM-side TTFT Speedup | Video-3D-LLM Retained (10%) | VLM-3R Retained (10%) |
| :---: | :---: | :---: | :---: |
| **6,272 → 627** (10% budget) | **4.32×** (`680.8 ms → 157.5 ms`) | **95.4%** (+5.7 pts vs. SOTA) | **89.5%** (+2.9 pts vs. SOTA) |

---

## News & Release Roadmap

- **[AAAI 2027]** **Q3DPress** has been accepted to **AAAI 2027**!
- [x] Core `q3dpress` compression module (`QGS` + `AGF` + `SRP`) and `Video-3D-LLM` decoder integration
- [x] Cached single-GPU evaluation & native scoring scripts for **ScanQA** and **Scan2Cap**
- [ ] Full-split verification numbers for the refactored release runner
- [ ] Evaluation scripts for `ScanRefer`, `Multi3DRefer`, `SQA3D`, and `VLM-3R`

---

## Repository Layout

| Path | Description |
| --- | --- |
| `q3dpress/pruner.py` | Core Q3DPress pruner: QGS counterfactual scoring, AGF attention-weighted fusion with norm preservation, and vectorized Stage-II SRP. |
| `backends/video3d/llava/model/llava_arch.py` | Aligns 3D world coordinates and `0.10 m` voxel IDs with visual patches while keeping structural separator tokens intact. |
| `backends/video3d/llava/model/language_model/` | Integrates Q3DPress into the Qwen2 decoder (`llava_qwen.py`, `modeling_qwen2.py`) with projected-QKV reuse and source-exact KV caching. |
| `backends/video3d/llava/model/multimodal_encoder/` | Memory-efficient SigLIP vision tower (`siglip_encoder.py`) for 384 px / 27×27 patch checkpoints. |
| `scripts/prepare_backbone.py` | Exports the pinned upstream `Video-3D-LLM` Git revision and applies Q3DPress overrides into a clean runtime directory. |
| `prepare_cache.py`, `evaluate.py`, `score.py` | Uniform32 RGB-D preprocessing cache builder, greedy inference runner, and full-split native metric scorer. |
| `licenses/Video-3D-LLM-LICENSE` | Upstream Apache-2.0 license notice for Video-3D-LLM components. |

---

## Getting Started

### 1. Environment Setup

Follow the [Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM) installation guide for CUDA dependencies, then install `q3dpress` in editable mode so it can be imported from any working directory:

```bash
# Tested reference stack:
# Python 3.10, PyTorch 2.1.2+cu121, torchvision 0.16.2,
# Transformers 4.40.0.dev0 (commit 1c39974a4c4036fd641bc1191cc32799f85715a4),
# FlashAttention 2.5.8, Accelerate 0.33.0, NumPy 1.26.1
pip install -e . --no-deps --no-build-isolation
```

### 2. Prepare the Video-3D-LLM Runtime

Instead of vendoring the full upstream repository, `scripts/prepare_backbone.py` exports the pinned commit (`3ff70e8885a9c1de10dc719858a3fa63977ce9e3`) of [LaVi-Lab/Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM) and installs the Q3DPress overrides into a clean runtime folder:

```bash
git clone https://github.com/LaVi-Lab/Video-3D-LLM.git ../Video-3D-LLM
python scripts/prepare_backbone.py \
  --upstream ../Video-3D-LLM \
  --runtime ../q3dpress-runtime
```

> Use `--overwrite` if you want to regenerate an existing `../q3dpress-runtime` directory.

### 3. Checkpoints and Data

Prepare the ScanNet RGB-D frames, EmbodiedScan annotations, and processed validation JSONs (`scanqa_val_llava_style.json`, `scan2cap_val_llava_style.json`) following the [Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM) data guide.

Download the required checkpoints (replace the paths below with your local directories or HuggingFace Hub repo IDs):
- **Backbone (`--model`)**: Uniform-32 `Video-3D-LLM` Qwen checkpoint (e.g., `Video3D-LLM-LLaVA-Qwen-Uniform-32`).
- **Vision tower (`--vision-tower`)**: 384 px, 27-layer SigLIP checkpoint (`google/siglip-so400m-patch14-384` — ensure its `vision_config` matches the 27-layer, 384×384 / patch-14 checkpoint expected by `siglip_encoder.py`).

### 4. Build Uniform32 Scene Caches (First Run Only)

Build the read-only scene cache keyed by scene ID, uniform 32-frame sampling, 384×384 center crop, and explicit 3D coordinates:

```bash
backbone_dir="$(cd ../Video-3D-LLM && pwd)"
runtime_dir="$(cd ../q3dpress-runtime && pwd)"
data_dir="$backbone_dir/data"
scene_cache="$backbone_dir/results/preprocess_cache/default"

for task in scanqa scan2cap; do
  python prepare_cache.py \
    --runtime "$runtime_dir" \
    --data "$data_dir" \
    --questions "$data_dir/processed/${task}_val_llava_style.json" \
    --cache "$scene_cache"
done
```

### 5. Evaluate and Score at 10% Token Retention

```bash
mkdir -p predictions

set -e
for task in scanqa scan2cap; do
  annotations="$data_dir/processed/${task}_val_llava_style.json"

  CUDA_VISIBLE_DEVICES=0 python evaluate.py \
    --task "$task" \
    --runtime "$runtime_dir" \
    --model "/path/to/Video3D-LLM-LLaVA-Qwen-Uniform-32" \
    --vision-tower "/path/to/siglip-so400m-patch14-384" \
    --cache "$scene_cache" \
    --questions "$annotations" \
    --keep 0.10 \
    --output "predictions/${task}.jsonl"

  python score.py \
    --task "$task" \
    --runtime "$runtime_dir" \
    --questions "$annotations" \
    --predictions "predictions/${task}.jsonl" \
    --keep 0.10 \
    --output "predictions/${task}-metrics.json"
done
```

**Useful CLI options:**
- `--limit 16`: Run a quick smoke test on the first 16 questions.
- `--keep 0.05` / `--keep 0.025`: Evaluate under 5% (`314` tokens) or 2.5% (`157` tokens) budgets.
- `--layer`, `--intermediate-keep`, `--voxel-size`, `--merge-alpha`, `--spatial-sigma`: Override Q3DPress hyperparameters for ablations.
- `--overwrite`: Allow overwriting an existing prediction JSONL file.
- `Q3DPRESS_DEBUG_PATH=debug.jsonl`: Optionally dump per-sample compression diagnostics.

---

## Expected Results (Video-3D-LLM, 32 Frames)

Reported paper results on **Video-3D-LLM** (`6,272` uncompressed visual tokens, `448` structural tokens preserved):

| Budget | Tokens Kept | Scan2Cap BLEU-4 | Scan2Cap CIDEr | ScanQA CIDEr | ScanQA EM |
| --- | :---: | :---: | :---: | :---: | :---: |
| Uncompressed | 6,272 | 41.40 | 84.29 | 102.04 | 30.14 |
| **Q3DPress (10%)** | **627** | **39.05** | **72.02** | **97.78** | **28.88** |
| **Q3DPress (5%)** | **314** | **37.35** | **65.41** | **96.31** | **28.34** |
| **Q3DPress (2.5%)** | **157** | **35.43** | **56.93** | **91.46** | **26.63** |

### Evaluation Contract

- **Token flow (`keep = 0.10`)**: `6,272` visual content tokens → Stage I (`0.10 m` voxels, `1,568` groups, `merge_alpha = 1.0`) → Stage II (`spatial_sigma = 0.4 m`, `627` retained tokens) after decoder layer `2` (zero-based). All `448` structural separators are kept.
- **ScanQA validation**: `4,675` questions scored with Video-3D-LLM's CIDEr (×100) and exact-match (EM).
- **Scan2Cap validation**: `2,068` entries (including `373` missing proposals receiving the upstream empty prediction) scored with corpus BLEU-4 (×100) and CIDEr (×100).
- **Per-sample caching note**: `evaluate.py` reuses visual encoder/projector outputs across questions sharing the same video, while recomputing query-conditioned group scores, anchors, fusion, pruning, and greedy decoding for every question.

---

## Citation

If you find Q3DPress useful for your research, please consider citing our paper:

```bibtex
@inproceedings{qiao2027q3dpress,
  title     = {From Tokens to Physical Evidence: Query-Aware Visual Compression for Efficient 3D-VLMs},
  author    = {Qiao, Mu and Yin, Jie and Zhuge, Yunzhi and Zhang, Lu and Lu, Huchuan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

---

## License & Acknowledgements

This project is released under the [Apache License 2.0](LICENSE).

Our implementation builds upon [Video-3D-LLM](https://github.com/LaVi-Lab/Video-3D-LLM), [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [Qwen2](https://github.com/QwenLM/Qwen2.5), and [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384). Original copyright notices are preserved in modified backend files, and the upstream Video-3D-LLM license is included in [licenses/Video-3D-LLM-LICENSE](licenses/Video-3D-LLM-LICENSE).
