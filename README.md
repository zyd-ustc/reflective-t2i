# Reflective T2I (`v1`)

**Model-agnostic mid-trajectory self-reflection and state correction for frozen flow-matching text-to-image generators.**

Instead of generating a full image and resampling from scratch when compositional errors occur, Reflective T2I inspects an early lookahead preview at intermediate progress $p_0$, applies a window-bounded latent/pixel flow correction while keeping the base generator frozen, and hands control back to the native sampler.

```
Native Prefix (0 → p₀) ──► 3-Step Euler Preview ──► VLM Visual Critique
                                                            │
                                               ┌────────────┴────────────┐
                                           satisfied                   edit
                                               │                         ▼
                                               │     Stage 1: Forward Flow Bridge (p₀ → p_stop)
                                               │     + Asymmetric Restart Projection → Native Tail
                                               │                         ▼
                                               │     Closed-Loop Visual Verification
                                               │           ┌─────────────┴─────────────┐
                                               │       satisfied                  still edit
                                               │           │                           ▼
                                               │           │     Stage 2: Shallow Rewind (p₀ → p_rew)
                                               │           │     → Flow Bridge → Restart → Native Tail
                                               ▼           ▼                           ▼
                                      Native Tail     Keep Stage 1               Escalated Output
```

---

## Core Ideas

1. **Mid-Trajectory Intervention**: Intervening at early progress $p_0$ reuses the shared high-noise prefix (`52%–68%` of total sampling steps) rather than discarding the trajectory and resampling from $p = 0$.
2. **Window-Bounded Flow Bridge**: A learned velocity corrector transports the intermediate state toward the edited target strictly inside $[p_{\text{start}}, p_{\text{stop}}]$, leaving unchanged regions invariant and landing on the native target manifold at exit.
3. **Manifold-Preserving Shallow Rewind**: When an edit requires global spatial rearrangement (e.g., object relocation or counting), a variance-preserving rewind $p_0 \to p_{\text{rew}}$ relaxes geometric lock-in without leaving the native noisy manifold.
4. **Training-Free Asymmetric Restart Projection**: Re-noising the edited semantic draft at $p_{\text{restart}}$ and finishing with the frozen generator restores photorealistic sharpness with zero additional training.
5. **Action-Label-Free Progressive Escalation**: Triggered prompts first attempt minimal-perturbation forward correction to preserve background fidelity, escalating to shallow rewind only if visual verification remains unsatisfied.

---

## Supported Backbones

One unified framework spans single-stream latent, dual-stream latent, and pixel-space unified architectures:

| Backbone | Flow Space | Config | Window `[p₀, p_stop]` | Rewind `p_rew` | Restart `p_restart` |
|---|---|---|---:|---:|---:|
| **Z-Image Base 6B** | 16-ch VAE Latent | [z_image.json](configs/reflective_t2i/z_image.json) | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SD3.5-Large 8B** | 16-ch VAE Latent | [sd35.json](configs/reflective_t2i/sd35.json) | `[0.24, 0.52]` | `0.16` | `0.26` |
| **SenseNova-U1.5-8B-MoT** | 3-ch RGB Pixel | [sensenova_u15.json](configs/reflective_t2i/sensenova_u15.json) | `[0.36, 0.60]` | `0.24` | `0.32` |

---

## Benchmark Results (`4,033` Compositional Prompts)

Evaluated with frozen deterministic seeds and an independent `Qwen3-VL-8B-Instruct` judge across four standard compositional benchmarks.

### Z-Image Base 6B

| Benchmark (`N`) | Native | Forward Bridge | Shallow Rewind | **Reflective T2I (Ours)** | Gain (95% CI) | Fix / Damage |
|---|---:|---:|---:|---:|---:|---:|
| **GenEval** (`553`, Macro) | `84.35%` | `86.95%` | `88.32%` | **`88.66%`** | **`+4.31 pp`** | `27 / 2` |
| **GenEval** (`553`, Micro) | `83.73%` | `86.44%` | `87.88%` | **`88.25%`** | **`+4.52 pp`** `[+2.71, +6.51]` | `27 / 2` |
| **GenEval2** (`800`, Exact) | `17.88%` | `20.62%` | `20.12%` | **`22.62%`** | **`+4.75 pp`** `[+3.25, +6.38]` | `41 / 3` |
| **GenEval++** (`280`) | `68.21%` | `74.29%` | `73.57%` | **`76.43%`** | **`+8.21 pp`** `[+4.64, +11.79]` | `25 / 2` |
| **T2I-CompBench++** (`2,400`) | `69.33%` | `71.04%` | `72.67%` | **`72.83%`** | **`+3.50 pp`** `[+2.42, +4.54]` | `131 / 47` |

### SD3.5-Large 8B

| Benchmark (`N`) | Native | Forward Bridge | Shallow Rewind | **Reflective T2I (Ours)** | Gain (95% CI) | Fix / Damage |
|---|---:|---:|---:|---:|---:|---:|
| **GenEval** (`553`, Macro) | `76.89%` | `80.71%` | `80.16%` | **`81.08%`** | **`+4.19 pp`** | `30 / 6` |
| **GenEval** (`553`, Micro) | `76.31%` | `80.29%` | `79.75%` | **`80.65%`** | **`+4.34 pp`** `[+2.35, +6.51]` | `30 / 6` |
| **GenEval2** (`800`, Exact) | `11.12%` | `12.88%` | `13.00%` | **`14.25%`** | **`+3.12 pp`** `[+1.62, +4.62]` | `32 / 7` |
| **GenEval++** (`280`) | `40.36%` | `46.07%` | `46.07%` | **`46.79%`** | **`+6.43 pp`** `[+2.14, +10.71]` | `27 / 9` |
| **T2I-CompBench++** (`2,400`) | `61.25%` | `63.08%` | `63.54%` | **`64.71%`** | **`+3.46 pp`** `[+2.25, +4.67]` | `146 / 63` |

*SenseNova-U1.5-8B-MoT `v1` results will be added upon completion of full-corpus training. Full per-category breakdowns and compute-efficiency comparisons are in [docs/evaluation.md](docs/evaluation.md).*

---

## Quick Start

```bash
# Train a mid-trajectory corrector
torchrun --nproc_per_node=16 scripts/run_reflective_t2i.py train \
  --config configs/reflective_t2i/z_image.json \
  --out ./outputs/z_image_corrector

# Run closed-loop reflective generation
python scripts/run_reflective_t2i.py infer \
  --config configs/reflective_t2i/z_image.json \
  --checkpoint ./outputs/z_image_corrector/step_002500/corrector_ema.pt \
  --observer-url http://127.0.0.1:8192/v1 \
  --prompt "a photo of a red mug to the left of two blue books" \
  --seed 42 --out ./outputs/infer_demo
```

---

## Documentation

| Document | Contents |
|---|---|
| [Data](docs/data.md) | 1.2M paired editing corpus, split isolation, and 4 compositional benchmarks (`4,033` prompts) |
| [Training](docs/train.md) | Window-bounded flow bridge, shallow rewind, multi-step rollout supervision, and launch commands |
| [Inference](docs/inference.md) | Closed-loop visual reflection, asymmetric restart projection, progressive escalation, and usage |
| [Evaluation](docs/evaluation.md) | Per-category benchmark breakdowns and sampling-compute efficiency analysis |

## Repository Structure

```
configs/reflective_t2i/           # Backbone configurations (z_image, sd35, sensenova_u15)
docs/                             # Data, training, inference, and evaluation guides
qwen_latent_cot/reflective_t2i/   # Core framework (core, editors, generators, observers, training)
qwen_latent_cot/benchmarks/       # Compositional benchmark scorers
scripts/                          # Training and inference entrypoints
tests/                            # Unit test suite
```
