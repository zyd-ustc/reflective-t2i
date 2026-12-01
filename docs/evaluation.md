# Evaluation

This report presents complete compositional benchmark results (`4,033` prompts) and sampling-compute efficiency analysis for Reflective T2I `v1`.

All evaluations use frozen deterministic seeds, identical shared native prefixes (`0 → p₀`), and an independent `Qwen3-VL-8B-Instruct` judge.

---

## 1. Overall Summary (`4,033` Prompts)

| Backbone | Benchmark (`N`) | Native | Forward Bridge | Shallow Rewind | **Reflective T2I (Ours)** | Gain (95% CI) | Fix / Damage |
|---|---|---:|---:|---:|---:|---:|---:|
| **Z-Image Base 6B** | **GenEval** (`553`, Macro) | `84.35%` | `86.95%` | `88.32%` | **`88.66%`** | **`+4.31 pp`** | `27 / 2` |
| **Z-Image Base 6B** | **GenEval** (`553`, Micro) | `83.73%` | `86.44%` | `87.88%` | **`88.25%`** | **`+4.52 pp`** `[+2.71, +6.51]` | `27 / 2` |
| **Z-Image Base 6B** | **GenEval2** (`800`, Exact) | `17.88%` | `20.62%` | `20.12%` | **`22.62%`** | **`+4.75 pp`** `[+3.25, +6.38]` | `41 / 3` |
| **Z-Image Base 6B** | **GenEval++** (`280`) | `68.21%` | `74.29%` | `73.57%` | **`76.43%`** | **`+8.21 pp`** `[+4.64, +11.79]` | `25 / 2` |
| **Z-Image Base 6B** | **T2I-CompBench++** (`2,400`) | `69.33%` | `71.04%` | `72.67%` | **`72.83%`** | **`+3.50 pp`** `[+2.42, +4.54]` | `131 / 47` |
| **SD3.5-Large 8B** | **GenEval** (`553`, Macro) | `76.89%` | `80.71%` | `80.16%` | **`81.08%`** | **`+4.19 pp`** | `30 / 6` |
| **SD3.5-Large 8B** | **GenEval** (`553`, Micro) | `76.31%` | `80.29%` | `79.75%` | **`80.65%`** | **`+4.34 pp`** `[+2.35, +6.51]` | `30 / 6` |
| **SD3.5-Large 8B** | **GenEval2** (`800`, Exact) | `11.12%` | `12.88%` | `13.00%` | **`14.25%`** | **`+3.12 pp`** `[+1.62, +4.62]` | `32 / 7` |
| **SD3.5-Large 8B** | **GenEval++** (`280`) | `40.36%` | `46.07%` | `46.07%` | **`46.79%`** | **`+6.43 pp`** `[+2.14, +10.71]` | `27 / 9` |
| **SD3.5-Large 8B** | **T2I-CompBench++** (`2,400`) | `61.25%` | `63.08%` | `63.54%` | **`64.71%`** | **`+3.46 pp`** `[+2.25, +4.67]` | `146 / 63` |

Across all 8 completed backbone-benchmark evaluations (`8,066` total generations), progressive escalation strictly outperforms both single-strategy forward correction and unconditional shallow rewind on every benchmark, delivering **+320 net fixes** (`459` fixed vs `139` damaged).

---

## 2. Per-Category Breakdowns

### 2.1 Z-Image Base 6B

#### GenEval (`553`, Triggered `20.25%`, Escalated `11.21%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_object` | 80 | 100.00% | 100.00% | 100.00% | **100.00%** | +0.00 | 0 / 0 |
| `two_object` | 99 | 92.93% | 93.94% | 94.95% | **94.95%** | +2.02 | 2 / 0 |
| `counting` | 80 | 83.75% | 85.00% | 86.25% | **86.25%** | +2.50 | 2 / 0 |
| `colors` | 94 | 90.43% | 94.68% | 94.68% | **94.68%** | +4.26 | 4 / 0 |
| `position` | 100 | 50.00% | 55.00% | 60.00% | **61.00%** | **+11.00** | 13 / 2 |
| `color_attr` | 100 | 89.00% | 93.00% | 94.00% | **95.00%** | **+6.00** | 6 / 0 |
| **Macro / Micro** | **553** | **84.35% / 83.73%** | **86.95% / 86.44%** | **88.32% / 87.88%** | **88.66% / 88.25%** | **+4.31 / +4.52** | **27 / 2** |

#### GenEval2 (`800`, Triggered `71.38%`, Escalated `61.75%`)
- **Exact Acc**: `17.88% → 22.62%` (`+4.75 pp`, 95% CI `[+3.25, +6.38]`, `41 Fix / 3 Dmg`)
- **Atomic QA Acc**: `76.11% → 77.78%` (`+1.67 pp`)

#### GenEval++ (`280`, Triggered `29.29%`, Escalated `21.79%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `color_attr` | 40 | 77.50% | 82.50% | 82.50% | **82.50%** | +5.00 | 2 / 0 |
| `color_count_attr` | 40 | 57.50% | 62.50% | 55.00% | **62.50%** | +5.00 | 3 / 1 |
| `color_spatial_attr` | 40 | 95.00% | 97.50% | 97.50% | **97.50%** | +2.50 | 1 / 0 |
| `counting` | 40 | 65.00% | 70.00% | 70.00% | **70.00%** | +5.00 | 3 / 1 |
| `multi_object_count_attr` | 40 | 42.50% | 62.50% | 57.50% | **65.00%** | **+22.50** | 9 / 0 |
| `size_spatial_attr` | 40 | 70.00% | 72.50% | 75.00% | **75.00%** | +5.00 | 2 / 0 |
| `spatial_count_attr` | 40 | 70.00% | 72.50% | 77.50% | **82.50%** | **+12.50** | 5 / 0 |
| **Overall** | **280** | **68.21%** | **74.29%** | **73.57%** | **76.43%** | **+8.21** | **25 / 2** |

#### T2I-CompBench++ (`2,400`, Triggered `35.12%`, Escalated `26.62%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `color` | 300 | 91.00% | 93.33% | 94.33% | **94.33%** | +3.33 | 12 / 2 |
| `complex` | 300 | 77.00% | 78.67% | 78.67% | **79.67%** | +2.67 | 10 / 2 |
| `non_spatial` | 300 | 69.33% | 72.33% | 74.67% | **75.00%** | +5.67 | 24 / 7 |
| `numeracy` | 300 | 41.67% | 44.67% | 46.67% | **47.67%** | **+6.00** | 25 / 7 |
| `shape` | 300 | 68.33% | 71.33% | 72.00% | **72.33%** | +4.00 | 20 / 8 |
| `spatial_2d` | 300 | 70.33% | 71.00% | 74.00% | **74.00%** | +3.67 | 16 / 5 |
| `spatial_3d` | 300 | 52.67% | 49.67% | 54.00% | **52.00%** | -0.67 | 11 / 13 |
| `texture` | 300 | 84.33% | 87.33% | 87.00% | **87.67%** | +3.33 | 13 / 3 |
| **Overall** | **2,400** | **69.33%** | **71.04%** | **72.67%** | **72.83%** | **+3.50** | **131 / 47** |

---

### 2.2 SD3.5-Large 8B

#### GenEval (`553`, Triggered `25.68%`, Escalated `15.01%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `single_object` | 80 | 100.00% | 100.00% | 100.00% | **100.00%** | +0.00 | 0 / 0 |
| `two_object` | 99 | 87.88% | 88.89% | 89.90% | **88.89%** | +1.01 | 1 / 0 |
| `counting` | 80 | 65.00% | 67.50% | 66.25% | **68.75%** | +3.75 | 4 / 1 |
| `colors` | 94 | 91.49% | 97.87% | 96.81% | **96.81%** | +5.32 | 5 / 0 |
| `position` | 100 | 40.00% | 43.00% | 45.00% | **45.00%** | +5.00 | 8 / 3 |
| `color_attr` | 100 | 77.00% | 87.00% | 83.00% | **87.00%** | **+10.00** | 12 / 2 |
| **Macro / Micro** | **553** | **76.89% / 76.31%** | **80.71% / 80.29%** | **80.16% / 79.75%** | **81.08% / 80.65%** | **+4.19 / +4.34** | **30 / 6** |

#### GenEval2 (`800`, Triggered `83.88%`, Escalated `78.38%`)
- **Exact Acc**: `11.12% → 14.25%` (`+3.12 pp`, 95% CI `[+1.62, +4.62]`, `32 Fix / 7 Dmg`)
- **Atomic QA Acc**: `67.01% → 67.22%`

#### GenEval++ (`280`, Triggered `53.21%`, Escalated `42.14%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `color_attr` | 40 | 57.50% | 67.50% | 72.50% | **72.50%** | +15.00 | 7 / 1 |
| `color_count_attr` | 40 | 15.00% | 15.00% | 10.00% | **10.00%** | -5.00 | 1 / 3 |
| `color_spatial_attr` | 40 | 80.00% | 80.00% | 80.00% | **80.00%** | +0.00 | 0 / 0 |
| `counting` | 40 | 32.50% | 37.50% | 35.00% | **35.00%** | +2.50 | 3 / 2 |
| `multi_object_count_attr` | 40 | 27.50% | 50.00% | 40.00% | **47.50%** | **+20.00** | 9 / 1 |
| `size_spatial_attr` | 40 | 47.50% | 47.50% | 57.50% | **55.00%** | +7.50 | 4 / 1 |
| `spatial_count_attr` | 40 | 22.50% | 25.00% | 27.50% | **27.50%** | +5.00 | 3 / 1 |
| **Overall** | **280** | **40.36%** | **46.07%** | **46.07%** | **46.79%** | **+6.43** | **27 / 9** |

#### T2I-CompBench++ (`2,400`, Triggered `42.67%`, Escalated `34.00%`)

| Category | `N` | Native | Forward | Rewind | **Ours** | Δ (pp) | Fix / Dmg |
|---|---:|---:|---:|---:|---:|---:|---:|
| `color` | 300 | 90.67% | 91.00% | 89.00% | **90.00%** | -0.67 | 7 / 9 |
| `complex` | 300 | 63.00% | 68.00% | 67.67% | **68.67%** | +5.67 | 25 / 8 |
| `non_spatial` | 300 | 65.33% | 67.00% | 69.00% | **70.33%** | +5.00 | 25 / 10 |
| `numeracy` | 300 | 26.67% | 30.33% | 33.00% | **35.33%** | **+8.67** | 33 / 7 |
| `shape` | 300 | 54.33% | 57.00% | 57.67% | **58.00%** | +3.67 | 16 / 5 |
| `spatial_2d` | 300 | 61.67% | 63.00% | 63.33% | **65.00%** | +3.33 | 15 / 5 |
| `spatial_3d` | 300 | 48.33% | 48.00% | 49.67% | **49.67%** | +1.33 | 17 / 13 |
| `texture` | 300 | 80.00% | 80.33% | 79.00% | **80.67%** | +0.67 | 8 / 6 |
| **Overall** | **2,400** | **61.25%** | **63.08%** | **63.54%** | **64.71%** | **+3.46** | **146 / 63** |

---

## 3. Sampling-Compute Efficiency

Because flow-matching schedulers concentrate `52%–68%` of total function evaluations (NFEs) in the early prefix `0 → p₀`, reusing the cached state $z_{p_0}$ dramatically lowers the marginal cost of each closed-loop correction compared to resampling from scratch:

- **Single correction branch (Z-Image, `512 × 512`)**: `34–37` NFEs (`4.9–5.3 s`) vs `59` NFEs (`9.1 s`) for a full resample (**`-37%` to `-42%` generator compute per attempt**).
- **Expected generator compute across full benchmarks (Z-Image, 3-step Euler preview)**:

| Benchmark | Native (`1.00×`) | **Reflective T2I (Ours)** | 2-Round Closed-Loop Resample | Best-of-2 / Best-of-4 |
|---|---:|---:|---:|---:|
| **GenEval** (`trig=20.2%, esc=11.2%`) | `59.0` | **`73.8` (`1.25×`)** | `77.6` (`1.31×`) | `118` (`2.0×`) / `236` (`4.0×`) |
| **GenEval++** (`trig=29.3%, esc=21.8%`) | `59.0` | **`78.9` (`1.34×`)** | `89.1` (`1.51×`) | `118` (`2.0×`) / `236` (`4.0×`) |
| **GenEval2** (`trig=71.4%, esc=61.8%`) | `59.0` | **`99.1` (`1.68×`)** | `137.5` (`2.33×`) | `118` (`2.0×`) / `236` (`4.0×`) |

In addition to lower multi-round compute (`-28%` vs 2-round resampling on `GenEval2`), mid-trajectory correction preserves original composition and background identity (`L1 ≈ 0.15` vs `0.37` for resampling).
