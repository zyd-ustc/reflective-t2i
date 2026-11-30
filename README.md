# Reflective T2I (`reflective_t2i_v1`)

Model-agnostic closed-loop self-reflection, window-bounded flow-bridge correction, training-free asymmetric restart projection, and action-label-free progressive escalation for frozen flow-matching text-to-image generators (**Z-Image Base 6B**, **SD3.5-Large 8B**, **SenseNova-U1.5-8B-MoT**).

```
Native Prefix (0 → p₀) ──► 4-Step Lookahead Preview ──► VLM Observer + ReflectionPolicy
                                                                    │
                                                       ┌────────────┴────────────┐
                                                   satisfied                   edit
                                                       │                         ▼
                                                       │       Stage 1: Minimal-Perturbation Bridge (p₀ → p_stop)
                                                       │       + Asymmetric Restart Projection (x₁ → FixStd → p_restart)
                                                       │                         ▼
                                                       │       Closed-Loop Verification (VLM Observer, zero action tags)
                                                       │             ┌───────────┴───────────┐
                                                       │         satisfied                still edit
                                                       │             │                       ▼
                                                       │             │     Stage 2 Escalation from z_{p0}:
                                                       │             │     Manifold-Preserving Rewind (p₀ → p_rew)
                                                       │             │     → Bridge (p_rew → p_stop) → Restart Projection
                                                       ▼             ▼                       ▼
                                              Native Tail (p₀ → 1)  Keep Fwd Output   Native Tail (p_restart → 1)
```

## Canonical Backbones & Configs

All three generator families share one unified training, inference, and 4-benchmark evaluation pipeline (`build_generator`, `train_corrector`, `IsochronicTransitionV2`, `ReflectiveT2IPipeline`):

| Backbone | Architecture & Flow Space | Config | Window `[p₀, p_stop]` | Rewind `p_rew` | Restart `p_restart` |
|---|---|---|---|---:|---:|
| **Z-Image Base 6B** | Single-Stream S3-DiT (16-ch VAE latent) | [z_image.json](configs/reflective_t2i/z_image.json) | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SD3.5-Large 8B** | Dual-Stream MMDiT (16-ch VAE latent) | [sd35.json](configs/reflective_t2i/sd35.json) | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SenseNova-U1.5-8B-MoT** | Unified Pixel-Space MoT (3-ch RGB, frozen UND) | [sensenova_u15.json](configs/reflective_t2i/sensenova_u15.json) | `[0.36, 0.60]` | `0.24` | `0.32` |

## Documentation

| Document | Scope |
|---|---|
| [Data](docs/data.md) | 400k semantically balanced corpus, source-family split isolation, `shared_field_of_view_v2` canvas geometry, and 4 frozen benchmarks (`4,033` prompts) |
| [Training](docs/train.md) | Full-DiT / GEN-branch training (FSDP + EMA), window-bounded flow bridge with manifold-preserving shallow rewind, re-anchored SOAR rollout, velocity MSE + spatial-gradient L1 |
| [Inference](docs/inference.md) | `ReflectiveT2IPipeline`, training-free asymmetric restart projection (`x₁` + calibrated fixed-std AdaIN), progressive reflective escalation, and `vllm-ascend` serving |
| [Evaluation](docs/evaluation.md) | Full `4,033`-prompt results across Z-Image, SD3.5, and SenseNova-U1.5 including the latest `C_P1_Escalate` benchmark |

## Headline Benchmark Results (`4,033` Prompts, `Qwen3-VL-8B` Official Rubrics)

### Latest Production Pipeline (`Full-DiT` + Asymmetric Restart + Progressive Escalation `C_P1_Escalate`, Z-Image Base 6B)

| Benchmark (`n` / triggered) | `A_native` | `C_old_LoRA` (R1) | `C_P1_Fwd` | `C_P1_Rew16` | **`C_P1_Escalate`** | `B_rewrite_resample` | `Δ vs A` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GenEval** (`553` / `92`) | `0.8373` | `0.8626` | `0.8590` | `0.8626` | **`0.8716`**\* | `0.8843` | **`+3.43%`** |
| **GenEval2** (`800` / `467`) | `0.1812` | `0.2200` | `0.2200` | `0.2325` | **`0.2400`** | `0.2462` | **`+5.87%`** `[+4.25,+7.62]` |
| **GenEval++** (`280` / `77`) | `0.6929` | `0.7321` | `0.7143` | `0.7536` | **`0.7571`** | `0.7464` | **`+6.43%`** `[+2.86,+10.00]` |
| **T2I-CompBench++** (`2400` / `634`) | `0.6942` | `0.7146` | `0.7179` | `0.7258` | **`0.7325`** | `0.7417` | **`+3.83%`** `[+2.83,+4.88]` |

*\*GenEval 553 reports the progressive escalation upper bound (`Fwd -> Rew16`); the three remaining benchmarks (`3,480` prompts) are live closed-loop `ReflectionPolicy` runs. Full cross-backbone tables (including SD3.5-Large and SenseNova-U1.5) are in [docs/evaluation.md](docs/evaluation.md).*

## Quick Start

```bash
# Train any of the 3 backbones (16-NPU FSDP/DDP, global batch 64 via grad_accum=4)
python -m torch.distributed.run --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --out /path/to/output_dir

# Single-prompt closed-loop inference with progressive escalation + asymmetric restart
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint /path/to/output_dir/step_012000 \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of a red mug to the left of two blue books" \
  --seed 42 --arm C_reflective --out /path/to/infer_out
```

## Repository Layout

```
configs/reflective_t2i/           # Canonical configs: z_image.json, sd35.json, sensenova_u15.json
docs/                             # Documentation: data.md, train.md, inference.md, evaluation.md
qwen_latent_cot/reflective_t2i/   # Core framework: core, editors, generators, observers, training, evaluation
qwen_latent_cot/benchmarks/       # Minimal official rubric scorers (GenEval / GenEval2 / GenEval++ / T2I-CompBench++)
scripts/                          # Entrypoints: run_reflective_t2i.py, bench_reflective_t2i64.py, launch_reflective64.py
tests/test_reflective_t2i.py      # Unit test suite
patches/                          # Ascend NPU patch for SenseNova-U1.5
output/                           # Archived benchmark summaries and efficiency reports
```
