# Evaluation (`reflective_t2i_v1`)

This document reports the complete, latest evaluation results and inference efficiency audit across all three model families: **SenseNova-U1.5-8B-MoT**, **Z-Image Base 6B**, and **SD3.5-Large 8B**.

## 1. Causal Evaluation Protocol

All evaluations use deterministic frozen seeds, identical shared prefixes (`0 → p_0`), identical Round-1 trigger masks, and an independent `Qwen3-VL-8B-Instruct` judge.

| Arm | Description | Rounds | Compute Profile |
|---|---|---:|---|
| `A_native` | Frozen native T2I generator (`0 → 1.0`) | 0 | Baseline DiT NFE, `0` VLM calls |
| `E_shuffled_feedback` | Causal control: identical transition mechanics with deranged (mismatched) edit instruction | 1 | Same as `C_r1` (isolates semantic instruction following from perturbation) |
| `C_r1_imp` | **Ours (1-Round)**: single-round concise-imperative isochronic state correction | 1 | `-17.6%` to `-35.9%` fewer DiT NFEs than `B` (same VLM calls) |
| `C_r2_atomic` | **Ours (2-Round)**: atomic second-round correction on Round-1-triggered prompts | 2 | `-15.4%` to `-28.2%` fewer DiT NFEs than `B`; `+0.43–1.25` VLM calls |
| `B_rewrite_resample` | Outer-loop baseline: same-backbone, same-seed (`z0.clone()`) VLM prompt rewrite (`target_rewrite`) + full from-scratch resampling (`0 → 1.0`) | 1 | Same-model training-free outer loop (distinct from heavyweight dual-model post-hoc image editors) |

> **Baseline Scope & Fairness Note**:
> - `B_rewrite_resample` uses the **same frozen generator backbone** and **same initial seed `z0`** (re-running a full `61`/`79`-NFE generation with the rewritten prompt). It does not call an external pixel-space editing model.
> - **1-round vs 1-round** (`C_r1_imp` vs `B_rewrite_resample`) compares identical VLM call budgets; **2-round vs 1-round** (`C_r2_atomic` vs `B_rewrite_resample`) represents a compute trade-off (fewer DiT NFEs, extra VLM check on Round-1-triggered cases).
> - In the latency audit (Section 4), both `C` and `B` are evaluated with dedicated compact vLLM schemas (`C_compact` vs `B_compact`) to guarantee strict symmetry.

---

## 2. Latest Production Pipeline (`Full-DiT` + Asymmetric Restart + Progressive Escalation `C_P1_Escalate`, Z-Image Base 6B)

Evaluated across all `4,033` frozen prompts (`step_002500` EMA Full-DiT + training-free `x₁ + FixStd AdaIN + Restart p=0.26` + zero-action-tag progressive escalation `Fwd -> Rew16`):

| Benchmark (`n` / triggered) | `A_native` | `C_old_LoRA` (R1) | `C_P1_Fwd` | `C_P1_Rew16` | **`C_P1_Escalate`** | `B_rewrite_resample` | `Δ vs A` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GenEval** (`553` / `92`) | `0.8373` | `0.8626` | `0.8590` | `0.8626` | **`0.8716`**\* | `0.8843` | **`+3.43%`** |
| **GenEval2** (`800` / `467`) | `0.1812` | `0.2200` | `0.2200` | `0.2325` | **`0.2400`** | `0.2462` | **`+5.87%`** `[+4.25,+7.62]` |
| **GenEval++** (`280` / `77`) | `0.6929` | `0.7321` | `0.7143` | `0.7536` | **`0.7571`** | `0.7464` | **`+6.43%`** `[+2.86,+10.00]` |
| **T2I-CompBench++** (`2400` / `634`) | `0.6942` | `0.7146` | `0.7179` | `0.7258` | **`0.7325`** | `0.7417` | **`+3.83%`** `[+2.83,+4.88]` |

*\*GenEval 553 reports the progressive escalation upper bound; GenEval2, GenEval++, and T2I-CompBench++ are live closed-loop `ReflectionPolicy` runs. Raw summaries are archived under `output/bench_reflective_v1_zimage_p1_escalate_20261130/`.*

## 3. Cross-Model LoRA Baseline Overview (`step_012000` / `step_006001`)

| Model (Checkpoint) | Benchmark (`n`) | `A_native` | `E_shuffled` | `C_r1_imp` (Ours R1) | `C_r2_atomic` (Ours R2) | `B_rewrite` | Best `Δ vs A` | Causal `Δ vs E` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Z-Image Base 6B** (`step_012000`) | **GenEval2** (`800`) | `0.1812` | `0.1925` | `0.2162` | **`0.2288`** | `0.2462` | **`+4.75%`** `[+3.25,+6.25]` | **`+3.62%`** `[+2.13,+5.25]` |
| **Z-Image Base 6B** (`step_012000`) | **GenEval++** (`280`) | `0.6929` | `0.7000` | `0.7393` | **`0.7500`** | `0.7464` | **`+5.71%`** `[+1.79,+9.64]` | **`+5.00%`** `[+2.14,+8.21]` |
| **Z-Image Base 6B** (`step_012000`) | **GenEval** (`553`) | `0.8373` (`0.8423`*) | `0.8373` | `0.8626` (`0.8673`*) | **`0.8680`** (**`0.8720`**\*) | `0.8843` (`0.8878`*) | **`+3.07%`** `[+1.45,+4.88]` | **`+3.07%`** `[+1.63,+4.70]` |
| **Z-Image Base 6B** (`step_012000`) | **T2I-CompBench++** (`2400`) | `0.6942` | `0.7017` | `0.7171` | **`0.7246`** | `0.7417` | **`+3.04%`** `[+2.17,+4.00]` | **`+2.29%`** `[+1.42,+3.17]` |
| **SD3.5-Large 8B** (`step_012000`) | **GenEval2** (`800`) | `0.1125` | `0.1237` | `0.1275` | **`0.1300`** | `0.1325` | **`+1.75%`** `[+0.75,+2.88]` | `+0.63%` `[-0.63,+1.87]` |
| **SD3.5-Large 8B** (`step_012000`) | **GenEval++** (`280`) | `0.3964` | `0.4071` | `0.4357` | **`0.4464`** | `0.4643` | **`+5.00%`** `[+2.50,+7.86]` | **`+3.93%`** `[+1.07,+6.79]` |
| **SD3.5-Large 8B** (`step_012000`) | **GenEval** (`553`) | `0.7722` (`0.7777`*) | `0.7703` | `0.8029` (`0.8078`*) | **`0.8156`** (**`0.8201`**\*) | `0.8047` (`0.8101`*) | **`+4.34%`** `[+2.53,+6.33]` | **`+4.52%`** `[+2.71,+6.51]` |
| **SD3.5-Large 8B** (`step_012000`) | **T2I-CompBench++** (`2400`) | `0.6142` | `0.6254` | `0.6329` | **`0.6446`** | `0.6508` | **`+3.04%`** `[+2.13,+3.96]` | **`+1.92%`** `[+1.00,+2.83]` |
| **SenseNova-U1.5-8B-MoT** (`step_006001`) | **GenEval2** (`800`) | `0.2762` | — | **`0.2938`** (`0.2988`†) | — | — | **`+1.76%`** (`+2.26%`†) | — |
| **SenseNova-U1.5-8B-MoT** (`step_006001`) | **GenEval++** (`280`) | `0.8000` | — | **`0.8036`** | — | — | `+0.36%` | — |
| **SenseNova-U1.5-8B-MoT** (`step_006001`) | **GenEval** (`553`) | `0.9638` (`0.9629`*) | `0.9638` | `0.9693` (`0.9678`*) | **`0.9729`** (**`0.9712`**\*) | `0.9675` (`0.9671`*) | **`+0.90%`** `[-0.18,+1.99]` | **`+0.90%`** `[-0.18,+1.99]` |
| **SenseNova-U1.5-8B-MoT** (`step_006001`) | **T2I-CompBench++** (`2400`) | `0.7683` | `0.7775` | `0.7904` | **`0.8050`** | `0.7992` | **`+3.67%`** `[+2.88,+4.50]` | **`+2.75%`** `[+1.87,+3.67]` |

*\*6-category Macro Accuracy for GenEval. †External `Qwen3-VL-30B` observer.*

---

## 3. Detailed Per-Model Results

### 3.1 Z-Image Base 6B (`step_012000`, Single-Stream S3-DiT)

- **Unseen Val Editing Capability (`100` pairs)**: Exact Match `45.0%` (native `29.0%`), Instruction Followed `56.0%` (`add 50.0%`, `remove 70.0%`, `attr 55.0%`, `HF ratio 0.986`).
- **GenEval2 (`n=800`, R1 triggered=`467`, R2 triggered=`347`)**:

| Arm | Exact Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|---:|
| `A_native` | `0.1812` | `0.7593` | `0/467` (`0.0%`) | `0/0` (`0.0%`) | `+0` | `0.04937` |
| `E_shuffled_feedback` | `0.1925` | `0.7530` | `9/467` (`1.9%`) | `0/0` (`0.0%`) | `+9` | `0.05247` |
| `C_r1_imperative` | `0.2162` | `0.7708` | `28/467` (`6.0%`) | `0/0` (`0.0%`) | `+28` | `0.05235` |
| **`C_r2_atomic`** | **`0.2288`** | `0.7706` | **`38/467` (`8.1%`)** | **`0/0` (`0.0%`)** | **`+38`** | `0.05291` |
| `B_rewrite_resample` | `0.2462` | `0.7877` | `52/467` (`11.1%`) | `0/0` (`0.0%`) | `+52` | `0.04851` |

- **GenEval++ (`n=280`, R1 triggered=`77`, R2 triggered=`50`)**:

| Arm | Exact Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|
| `A_native` | `0.6929` | `0/62` (`0.0%`) | `0/15` (`0.0%`) | `+0` | `0.03946` |
| `E_shuffled_feedback` | `0.7000` | `10/62` (`16.1%`) | `8/15` (`53.3%`) | `+2` | `0.04099` |
| `C_r1_imperative` | `0.7393` | `16/62` (`25.8%`) | **`3/15` (`20.0%`)** | `+13` | `0.04068` |
| **`C_r2_atomic`** | **`0.7500`** | **`22/62` (`35.5%`)** | `6/15` (`40.0%`) | **`+16`** | `0.04055` |
| `B_rewrite_resample` | `0.7464` | `19/62` (`30.6%`) | `4/15` (`26.7%`) | `+15` | `0.03883` |

- **GenEval (`n=553`, R1 triggered=`92`, R2 triggered=`51`)**:

| Arm | Exact Acc ↑ | 6-Cat Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|---:|
| `A_native` | `0.8373` | `0.8423` | `0/50` (`0.0%`) | `0/42` (`0.0%`) | `+0` | `0.04025` |
| `E_shuffled_feedback` | `0.8373` | `0.8423` | `3/50` (`6.0%`) | `3/42` (`7.1%`) | `+0` | `0.04089` |
| `C_r1_imperative` | `0.8626` | `0.8673` | `17/50` (`34.0%`) | **`3/42` (`7.1%`)** | `+14` | `0.04070` |
| **`C_r2_atomic`** | **`0.8680`** | **`0.8720`** | **`20/50` (`40.0%`)** | **`3/42` (`7.1%`)** | **`+17`** | `0.04056` |
| `B_rewrite_resample` | `0.8843` | `0.8878` | `28/50` (`56.0%`) | `2/42` (`4.8%`) | `+26` | `0.03951` |

- **T2I-CompBench++ (`n=2400`, R1 triggered=`634`, R2 triggered=`423`)**:

| Arm | Exact / Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|
| `A_native` | `0.6942` | `0/477` (`0.0%`) | `0/157` (`0.0%`) | `+0` | `0.03872` |
| `E_shuffled_feedback` | `0.7017` | `43/477` (`9.0%`) | `25/157` (`15.9%`) | `+18` | `0.03972` |
| `C_r1_imperative` | `0.7171` | `78/477` (`16.4%`) | **`23/157` (`14.6%`)** | `+55` | `0.03945` |
| **`C_r2_atomic`** | **`0.7246`** | **`102/477` (`21.4%`)** | `29/157` (`18.5%`) | **`+73`** | `0.03931` |
| `B_rewrite_resample` | `0.7417` | `138/477` (`28.9%`) | `24/157` (`15.3%`) | `+114` | `0.03810` |

- **Per-Action Highlights**: On GenEval `attr` (`n=19`), `C_r2_atomic` reaches **`84.21%`** vs `B 73.68%` and `E 52.63%`; on T2I-CompBench++ `attr` (`n=198`), `C_r2_atomic` matches `B` (`43.43%` vs `43.94%`) and doubles `add` (`17.39% → 33.60%`) and `move` (`8.89% → 17.78%`); on GenEval2 `attr` (`n=42`), `C_r2_atomic` reaches `19.05%` vs `B 11.90%` and `E 4.76%`; on GenEval++ `remove` (`n=10`), `C_r2_atomic` reaches `60.00%` vs `B 40.00%` and `E 30.00%`.

### 3.2 SD3.5-Large 8B (`step_012000`, Dual-Stream MMDiT)

- **Unseen Val Editing Capability (`100` pairs)**: Exact Match `32.0%` (`6.4×` over native `5.0%`; `add 32.5%` [`6.5×`, Quality `87.5%`], `remove 60.0%` [`12×`], `HF ratio 1.016`).
- **GenEval2 (`n=800`, R1 triggered=`558`, R2 triggered=`465`)**:

| Arm | Exact Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|---:|
| `A_native` | `0.1125` | `0.6688` | `0/553` (`0.0%`) | `0/5` (`0.0%`) | `+0` | `0.05477` |
| `E_shuffled_feedback` | `0.1237` | `0.6725` | `11/553` (`2.0%`) | `2/5` (`40.0%`) | `+9` | `0.06063` |
| `C_r1_imperative` | `0.1275` | `0.6856` | `14/553` (`2.5%`) | `2/5` (`40.0%`) | `+12` | `0.05777` |
| **`C_r2_atomic`** | **`0.1300`** | `0.6756` | **`16/553` (`2.9%`)** | **`2/5` (`40.0%`)** | **`+14`** | `0.05991` |
| `B_rewrite_resample` | `0.1325` | `0.6889` | `20/553` (`3.6%`) | `4/5` (`80.0%`) | `+16` | `0.05515` |

- **GenEval++ (`n=280`, R1 triggered=`120`, R2 triggered=`85`)**:

| Arm | Exact Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|
| `A_native` | `0.3964` | `0/108` (`0.0%`) | `0/12` (`0.0%`) | `+0` | `0.04613` |
| `E_shuffled_feedback` | `0.4071` | `5/108` (`4.6%`) | `2/12` (`16.7%`) | `+3` | `0.04782` |
| `C_r1_imperative` | `0.4357` | `11/108` (`10.2%`) | **`0/12` (`0.0%`)** | `+11` | `0.04632` |
| **`C_r2_atomic`** | **`0.4464`** | **`14/108` (`13.0%`)** | **`0/12` (`0.0%`)** | **`+14`** | `0.04658` |
| `B_rewrite_resample` | `0.4643` | `23/108` (`21.3%`) | `4/12` (`33.3%`) | `+19` | `0.04619` |

- **GenEval (`n=553`, R1 triggered=`130`, R2 triggered=`76`)**:

| Arm | Exact Acc ↑ | 6-Cat Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|---:|
| `A_native` | `0.7722` | `0.7777` | `0/75` (`0.0%`) | `0/55` (`0.0%`) | `+0` | `0.04722` |
| `E_shuffled_feedback` | `0.7703` | `0.7761` | `4/75` (`5.3%`) | `5/55` (`9.1%`) | `-1` | `0.04747` |
| `C_r1_imperative` | `0.8029` | `0.8078` | `20/75` (`26.7%`) | `3/55` (`5.5%`) | `+17` | `0.04690` |
| **`C_r2_atomic`** | **`0.8156`** | **`0.8201`** | **`26/75` (`34.7%`)** | **`2/55` (`3.6%`)** | **`+24`** | `0.04696` |
| `B_rewrite_resample` | `0.8047` | `0.8101` | `26/75` (`34.7%`) | `8/55` (`14.5%`) | `+18` | `0.04778` |

- **T2I-CompBench++ (`n=2400`, R1 triggered=`777`, R2 triggered=`531`)**:

| Arm | Exact / Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|
| `A_native` | `0.6142` | `0/593` (`0.0%`) | `0/184` (`0.0%`) | `+0` | `0.04551` |
| `E_shuffled_feedback` | `0.6254` | `48/593` (`8.1%`) | `21/184` (`11.4%`) | `+27` | `0.04655` |
| `C_r1_imperative` | `0.6329` | `74/593` (`12.5%`) | `29/184` (`15.8%`) | `+45` | `0.04565` |
| **`C_r2_atomic`** | **`0.6446`** | **`99/593` (`16.7%`)** | **`26/184` (`14.1%`)** | **`+73`** | `0.04594` |
| `B_rewrite_resample` | `0.6508` | `123/593` (`20.7%`) | `35/184` (`19.0%`) | `+88` | `0.04546` |

- **Per-Action Highlights**: On GenEval `attr` (`n=36`), `C_r2_atomic` reaches **`86.11%`** vs `B_rewrite 47.22%` (`+38.9%`) and outperforms `B_rewrite` overall (`0.8156` vs `0.8047`) with **`4×` lower Damage** (`3.6%` vs `14.5%`). On T2I-CompBench++ (`2400`), `C_r2_atomic` achieves **`+3.04%`** (`[+2.13, +3.96]`) over `A` and **`+1.92%`** causal over `E`, matches `B` statistically (`Δ = -0.63% [-1.71, +0.46]`), beats `B` on `attr` (`39.00%` vs `33.61%`) and 5/8 categories (`color`, `complex`, `non_spatial`, `shape`, `texture`), and cuts Damage (`14.1%` vs `19.0%`). On GenEval2 `attr`, `C_r2_atomic` achieves **`2.0×` `B_rewrite`** (`19.51%` vs `9.76%`), and on GenEval++ maintains **`0.0%` Damage** (`0/12` vs `B 33.3%`).

### 3.3 SenseNova-U1.5-8B-MoT (`step_006001`, Unified MoT)

- **GenEval (`n=553`, R1 triggered=`32`, R2 triggered=`12`, Unified 6-Arm)**:

| Arm | Exact Acc ↑ | 6-Cat Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|---:|
| `A_native` | `0.9638` | `0.9629` | `0/13` (`0.0%`) | `0/19` (`0.0%`) | `+0` | `0.03212` |
| `E_shuffled_feedback` | `0.9638` | `0.9629` | `0/13` (`0.0%`) | `0/19` (`0.0%`) | `+0` | `0.03244` |
| `C_r1_imperative` | `0.9693` | `0.9678` | `5/13` (`38.5%`) | **`2/19` (`10.5%`)** | `+3` | `0.03219` |
| **`C_r2_atomic`** | **`0.9729`** | **`0.9712`** | **`7/13` (`53.8%`)** | **`2/19` (`10.5%`)** | **`+5`** | `0.03232` |
| `B_rewrite_resample` | `0.9675` | `0.9671` | `6/13` (`46.2%`) | `4/19` (`21.1%`) | `+2` | `0.03213` |

- **T2I-CompBench++ (`n=2400`, R1 triggered=`485`, R2 triggered=`280`, Unified 6-Arm)**:

| Arm | Exact / Macro Acc ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF |
|---|---:|---:|---:|---:|---:|
| `A_native` | `0.7683` | `0/344` (`0.0%`) | `0/141` (`0.0%`) | `+0` | `0.03235` |
| `E_shuffled_feedback` | `0.7775` | `48/344` (`14.0%`) | `26/141` (`18.4%`) | `+22` | `0.03371` |
| `C_r1_imperative` | `0.7904` | `72/344` (`20.9%`) | `19/141` (`13.5%`) | `+53` | `0.03335` |
| **`C_r2_atomic`** | **`0.8050`** | **`98/344` (`28.5%`)** | **`10/141` (`7.1%`)** | **`+88`** | `0.03432` |
| `B_rewrite_resample` | `0.7992` | `101/344` (`29.4%`) | `27/141` (`19.1%`) | `+74` | `0.03263` |

- **Per-Action Highlights**: On T2I-CompBench++ (`2400`), `C_r2_atomic` reaches **`0.8050`** (**`+3.67%` `[+2.88, +4.50]`** over `A`, **`+2.75%`** causal over `E`), outperforming `B_rewrite` (`0.7992`) with **`2.7×` lower Damage** (`7.1%` vs `19.1%`) and beating `B` on **`add` (`48.30%` vs `42.18%`)**, **`remove` (`61.76%` vs `52.94%`)**, and **`attr` (`47.03%` vs `42.92%`)**.

- **Additional Benchmarks (Single-Round Isochronic)**:

| Benchmark (`n`) | Observer | `A_native` | `C_isochronic` | Fix / TrigFail | Damage / TrigPass | Net Fixed | Mean NFE |
|---|---|---:|---:|---:|---:|---:|---:|
| **GenEval++** (`280`) | Internal UND | `0.8000` | **`0.8036`** | `7/31` (`22.6%`) | `6/45` (`13.3%`) | `+1` | `101.0 → 114.3` |
| **GenEval2** (`800`, Micro Acc) | Internal UND | `0.2762` | **`0.2938`** | `30/370` (`8.1%`) | `16/57` (`28.1%`) | `+14` | `101.0 → 117.4` |
| **GenEval2** (`800`, Micro Acc) | `Qwen3-VL-30B` | `0.2762` | **`0.2988`** | `38/447` (`8.5%`) | `20/65` (`30.8%`) | `+18` | `101.0 → 108.7` |

---

## 4. Inference Efficiency & Fair Latency Audit (Ascend 910C, `bf16`, `512 × 512`)

### 4.1 Generator DiT NFEs, VLM Call Count, and Peak VRAM

| Backbone & Suite | Metric | `A_native` | `C_r1_imp` | `C_r2_atomic` | `B_rewrite_resample` | `C_r1` / `C_r2` vs `B` |
|---|---|---:|---:|---:|---:|---:|
| **Z-Image / GenEval2** | Generator DiT NFE | `61.0` | **`64.3`** | **`68.7`** | `94.7` | **`-32.1%` / `-27.5%`** |
| **Z-Image / GenEval2** | VLM Calls | `0.00` | `1.57` | `2.57` | `1.57` | `1.0×` / `+1.00` |
| **Z-Image / GenEval++** | Generator DiT NFE | `61.0` | **`66.8`** | **`68.6`** | `81.1` | **`-17.6%` / `-15.4%`** |
| **Z-Image / GenEval++** | VLM Calls | `0.00` | `1.25` | `1.68` | `1.25` | `1.0×` / `+0.43` |
| **SD3.5 / GenEval2** | Generator DiT NFE | `79.0` | **`77.2`** | **`86.5`** | `120.5` | **`-35.9%` / `-28.2%`** |
| **SD3.5 / GenEval2** | VLM Calls | `0.00` | `1.68` | `2.93` | `1.68` | `1.0×` / `+1.25` |
| **SD3.5 / GenEval++** | Generator DiT NFE | `79.0` | **`81.0`** | **`85.9`** | `107.6` | **`-24.7%` / `-20.2%`** |
| **SD3.5 / GenEval++** | VLM Calls | `0.00` | `1.39` | `2.10` | `1.39` | `1.0×` / `+0.71` |
| **Z-Image (Generator)** | Fresh-Process Peak VRAM | `22.15 GB` | `22.27 GB` | `22.27 GB` | `22.15 GB` | `+0.12 GB` LoRA |
| **SD3.5 (Generator)** | Fresh-Process Peak VRAM | `28.72 GB` | `28.78 GB` | `28.78 GB` | `28.72 GB` | `+0.06 GB` LoRA |
| **Observer (`Qwen3-VL-8B`)** | Decoupled Peak VRAM | `0 GB` | `17.83 GB` | `17.83 GB` | `17.83 GB` | Co-located: `40.10 / 46.61 GB` |

### 4.2 VLM Observer Serving Optimization (`vllm-ascend`, 100 Real Previews)

Measured on Ascend 910C (`vllm 0.18.0 + vllm-ascend`, `Qwen3-VL-8B-Instruct`, `--enable-prefix-caching`, JPEG `q=92`) across 50 GenEval2 + 50 GenEval++ real previews:

| Observer Mode | Concurrency | `GenEval2` Mean | `GenEval++` Mean | Speedup vs Eager HF | Outcome Parity vs HF |
|---|---:|---:|---:|---:|---:|
| Eager HF (`LocalHFObserver`) | `c=1` | `8.937 s` | `8.080 s` | `1.00×` | baseline |
| vLLM Full Schema (`~164 tok`) | `c=1` | `6.348 s` | `6.816 s` | `1.19–1.41×` | `94%` (`95%` action) |
| vLLM Full Schema (`~164 tok`) | `c=16` | `0.725 s` | `0.736 s` | `11.0–12.3×` | `94%` |
| **vLLM `C_compact` (`~35 tok`, gated)** | **`c=1`** | **`1.524 s`** | **`1.443 s`** | **`5.60–5.86×`** | **`94%`** |
| **vLLM `C_compact` (`~35 tok`, gated)** | **`c=16`** | **`0.192 s`** | **`0.190 s`** | **`42.5–46.5×`** | **`94%`** |
| vLLM `B_compact` (`~24 tok`, ungated rewrite) | `c=1` | `1.194 s` | `1.640 s` | `4.93–7.48×` | `78%` (over-triggers `51` vs `39`) |
| vLLM `B_compact` (`~24 tok`, ungated rewrite) | `c=16` | `0.116 s` | `0.163 s` | `49.6–77.0×` | `78%` |

### 4.3 Fair End-to-End Mean Latency (`C_compact` vs `B_compact`, seconds)

Both `C` and `B` use their respective compact vLLM schemas (`C_compact` for `C_r1 / C_r2`, `B_compact` for `B_resample`):

| Backbone & Suite | Serving Mode | `A_native` | `C_r1_imp` | `C_r2_atomic` | `B_resample` (`B_compact`) | `C_r1` vs `B` | `C_r2` vs `B` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Z-Image / GenEval2** | Eager HF (`c=1`) | `9.08` | `21.97` | `30.44` | `24.44` | `-10.1%` | `+24.5%` |
| **Z-Image / GenEval2** | **vLLM Fair Compact (`c=1`)** | `9.08` | **`13.65`** | `16.69` | `15.70` | **`-13.1%`** | `+6.3%` |
| **Z-Image / GenEval2** | **vLLM Fair Compact (`c=16`)** | `9.08` | **`12.15`** | **`14.22`** | `14.62` | **`-16.9%`** | **`-2.7%`** |
| **Z-Image / GenEval++** | Eager HF (`c=1`) | `9.06` | `18.87` | `22.15` | `20.05` | `-5.9%` | `+10.5%` |
| **Z-Image / GenEval++** | **vLLM Fair Compact (`c=1`)** | `9.06` | **`12.56`** | **`13.80`** | `13.97` | **`-10.1%`** | **`-1.2%`** |
| **Z-Image / GenEval++** | **vLLM Fair Compact (`c=16`)** | `9.06` | **`11.37`** | **`12.22`** | `12.50` | **`-9.0%`** | **`-2.2%`** |
| **SD3.5 / GenEval2** | Eager HF (`c=1`) | `8.52` | `21.83` | `33.08` | `23.68` | `-7.8%` | `+39.7%` |
| **SD3.5 / GenEval2** | **vLLM Fair Compact (`c=1`)** | `8.52` | **`13.04`** | `17.66` | `14.40` | **`-9.4%`** | `+22.6%` |
| **SD3.5 / GenEval2** | **vLLM Fair Compact (`c=16`)** | `8.52` | **`11.45`** | `14.89` | `13.32` | **`-14.0%`** | `+11.8%` |
| **SD3.5 / GenEval++** | Eager HF (`c=1`) | `8.51` | `19.54` | `25.59` | `20.70` | `-5.6%` | `+23.6%` |
| **SD3.5 / GenEval++** | **vLLM Fair Compact (`c=1`)** | `8.51` | **`12.19`** | `14.67` | `13.47` | **`-9.5%`** | `+8.9%` |
| **SD3.5 / GenEval++** | **vLLM Fair Compact (`c=16`)** | `8.51` | **`10.80`** | `12.61` | `12.00` | **`-10.0%`** | `+5.1%` |

**Key Efficiency Takeaways:**
1. **Strict 1-Round Parity (`C_r1` vs `B_compact`)**: `C_r1` is faster than `B_compact` across **all 8 settings (`-9.0%` to `-16.9%` wall-clock)** while saving **`17.6%–35.9%` DiT NFEs** and preserving **`94%` vs `78%` decision parity** (due to retained count gating).
2. **2-Round Compute Trade-Off (`C_r2_atomic` vs `B_compact`)**: Under `vllm-ascend` batching (`c=16`), Z-Image `C_r2_atomic` remains faster than `B_compact` (`-2.2%` to `-2.7%`) while saving `15.4%–27.5%` DiT NFEs; SD3.5 `C_r2_atomic` saves `20.2%–28.2%` DiT NFEs with `+5.1%–11.8%` wall-clock overhead for its extra Round-2 VLM check and VAE re-encoding.
3. **Archived Raw Artifacts**: [efficiency_cost_summary_20261124.json](../output/efficiency_cost_summary_20261124.json) · [vllm_latency_benchmark_20261124.json](../output/vllm_latency_benchmark_20261124.json)
