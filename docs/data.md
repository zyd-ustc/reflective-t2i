# Training and Evaluation Data

Reflective T2I trains lightweight state correctors using only paired editing triples `(source_image, target_image, edit_instruction)`—requiring no bounding boxes, no pixel masks, and no precomputed teacher trajectories.

## 1. Training Corpus (`400k` Semantically Balanced Dataset)

All three backbones (`SenseNova-U1.5-8B-MoT`, `Z-Image Base 6B`, `SD3.5-Large 8B`) are trained on the same 400k semantically balanced corpus:

| Split | Records | Manifest Location |
|---|---:|---|
| Train | `384,004` | `/data/zyd_workspace/isochronic_data_20261107/prod_1m_glm53_20261118/final_manifests/manifest_*.jsonl` |
| Validation | `8,022` | Same manifest glob (`split == "val"`) |
| Test | `8,072` | Same manifest glob (`split == "test"`) |
| **Total** | **`400,098`** | Sharded for 64-NPU DDP without replacement |

### Composition and Curation
- **6-Task Semantic Coverage (`392,377` pairs)**: Balanced across object addition (`add`), object removal (`remove`), attribute/color/material modification (`attr`), spatial repositioning (`move`), counting, and local compositional edits, curated and verified via `GLM-5.3-flash`.
- **Synthetic Counting & Spatial Pairs (`7,721` pairs)**: Targeted counting and spatial relation pairs generated on 64 NPUs with `Qwen-Image-2.1` and verified via dual-image consistency checks.

### Leakage Prevention and Canvas Geometry
1. **Strict Source-Family Split Isolation**: Partitioning enforces zero overlap of `source_family` and `prompt_family` across `train`, `val`, and `test`.
2. **Aspect-Preserving Shared Canvas (`shared_field_of_view_v2`)**: Source and target images are verified to share matching aspect ratios and uniformly scaled into a `512 × 512` shared field-of-view rectangle (padded regions marked `valid = 0`). Training losses are evaluated exclusively over `valid == 1` spatial regions.
3. **Training Data Pipeline (`qwen_latent_cot/reflective_t2i/training/dataset.py`)**: `ReflectiveEditPairDataset` streams sharded JSONL manifests with per-epoch shuffle without replacement, `move_oversample`, and `feedback_only` conditioning (`Edit request: <instruction>`).

## 2. Evaluation Benchmarks (`4,033` Frozen Prompts)

All models are evaluated on four frozen compositional text-to-image benchmarks with deterministic seeds and an independent `Qwen3-VL-8B-Instruct` judge:

| Benchmark | Prompts | Categories / Structure | Primary Metrics | Frozen Manifest |
|---|---:|---|---|---|
| **GenEval2** | `800` | Multi-atom compositional prompts (`atoms_1`..`atoms_5+`) with native VQA lists | Exact Acc (all-QA pass), Atomic QA Acc | `/data/zyd_workspace/bagel-LatentCoT/code/anchor-search-20261104/data/geneval2_800.jsonl` |
| **GenEval++** | `280` | 7 hard multi-constraint categories (`color_attr`, `counting`, `color_count_attr`, `color_spatial_attr`, `multi_object_count_attr`, `size_spatial_attr`, `spatial_count_attr`) | Exact Acc (checklist pass) | `/data/zyd_workspace/isochronic_data_20261107/benchmark_assets/frozen/outputs/0_eval62326_qwen27b_sixbench_20261019/foundation_v1/inputs/score_manifests/geneval_pp.jsonl` |
| **GenEval** | `553` | 6 standard categories (`single_object`, `two_object`, `counting`, `colors`, `position`, `color_attr`) | 6-Category Macro Acc, Micro Acc (include AND / exclude OR-fail clause logic) | `/data/zyd_workspace/isochronic_data_20261107/benchmark_assets/frozen/outputs/0_eval62326_qwen27b_sixbench_20261019/foundation_v1/inputs/score_manifests/geneval.jsonl` |
| **T2I-CompBench++** | `2,400` | 8 compositional categories (`color`, `shape`, `texture`, `2d_spatial`, `3d_spatial`, `non_spatial`, `numeracy`, `complex`) | Category Macro Acc, Micro Acc (checklist pass) | `/data/zyd_workspace/isochronic_data_20261107/benchmark_assets/frozen/outputs/0_eval62326_qwen27b_sixbench_20261019/foundation_v1/inputs/score_manifests/t2i_compbench_pp.jsonl` |
