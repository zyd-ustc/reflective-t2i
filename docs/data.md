# Data

Reflective T2I trains mid-trajectory state correctors purely from image editing triples `(source_image, target_image, edit_instruction)`—requiring no bounding boxes, no pixel masks, and no precomputed teacher trajectories.

---

## 1. Training Corpus (`1.2M` Image Editing Pairs)

All backbones are trained on a unified, deduplicated corpus of `1,200,000` training pairs covering object addition, removal, attribute/color/material modification, spatial relocation, counting, and local compositional edits.

| Split | Pairs | Usage |
|---|---:|---|
| **Train** | `1,200,000` | Stage-1 general editing capability |
| **Annealing Subset** | `384,004` | High-precision Stage-2 compositional refinement |
| **Validation** | `8,022` | Held-out model selection and visual inspection |
| **Test** | `8,072` | Held-out paired editing evaluation |

### Data Quality & Geometry Guarantees

- **Split Isolation**: Source families and prompt families are strictly partitioned across `train`, `val`, and `test` with zero overlap.
- **Aspect-Preserving Shared Canvas**: Source and target pairs are verified to share identical aspect ratios and scaled uniformly into a `512 × 512` shared field of view; padded regions are masked out from all training losses.
- **Feedback-Only Conditioning**: Instructions are formatted concisely (`Edit request: <instruction>`) so the corrector learns pure semantic transport independent of prompt verbosity.

---

## 2. Compositional Evaluation Suite (`4,033` Prompts)

All backbones are evaluated under deterministic seeds using four frozen compositional text-to-image benchmarks and an independent `Qwen3-VL-8B-Instruct` judge:

| Benchmark | Prompts | Focus | Primary Metrics |
|---|---:|---|---|
| **GenEval** | `553` | Single/two objects, counting, color, position, color attribution | 6-Category Macro Acc, Micro Acc |
| **GenEval2** | `800` | Multi-constraint compositional scenes (`1–5+` atomic constraints) | Exact Acc (all atoms pass), Atomic QA Acc |
| **GenEval++** | `280` | 7 hard multi-attribute / multi-object / spatial-count combinations | Exact Acc |
| **T2I-CompBench++** | `2,400` | Color, shape, texture, 2D/3D spatial, non-spatial, numeracy, complex | Overall & Per-Category Acc |
