# Full 553-Prompt GenEval Benchmark: Z-Image Stage 1 + Asymmetric Restart (`n=553`, triggered=`92`)

## 1. Full 553-Prompt GenEval Accuracy & Triggered Quality/Preservation
| Arm | Exact Acc | Macro Acc | Fix / TrigFail | Dmg / TrigPass | Net | Trig Q | Trig Blur | Trig Ghost | Trig BG | Trig L1 | Edit Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.8373** | 0.8423 | 0/50 (0.0%) | 0/42 (0.0%) | +0 | 10.00 | 0.0% | 0.0% | 10.00 | 0.0000 | 0.00s |
| `B_rewrite_resample` | **0.8843** | 0.8878 | 28/50 (56.0%) | 2/42 (4.8%) | +26 | 7.79 | 2.2% | 0.0% | 7.45 | 0.3736 | 9.09s |
| `C_S1_NoRestart` | **0.8535** | 0.8577 | 18/50 (36.0%) | 9/42 (21.4%) | +9 | 5.55 | 57.6% | 12.0% | 5.41 | 0.2218 | 2.53s |
| `C_P1_Fwd` | **0.8590** | 0.8638 | 17/50 (34.0%) | 5/42 (11.9%) | +12 | 7.72 | 6.5% | 0.0% | 8.39 | 0.1529 | 4.88s |
| `C_P1_Rew16` | **0.8626** | 0.8665 | 18/50 (36.0%) | 4/42 (9.5%) | +14 | 6.89 | 21.7% | 5.4% | 7.07 | 0.2373 | 5.34s |
| `C_P1_Adaptive` | **0.8662** | 0.8704 | 20/50 (40.0%) | 4/42 (9.5%) | +16 | 7.51 | 10.9% | 1.1% | 8.09 | 0.1687 | 4.95s |
| `E_Shuffled_P1` | **0.8409** | 0.8457 | 6/50 (12.0%) | 4/42 (9.5%) | +2 | 6.47 | 34.8% | 7.6% | 6.47 | 0.2406 | 5.32s |

## 2. Paired 95% Bootstrap CIs (553 prompts)
- `C_P1_Rew16 - A_native`: `+0.0253` 95% CI `[0.009, 0.0416]`
- `C_P1_Rew16 - E_Shuffled_P1 (causal)`: `+0.0217` 95% CI `[0.0072, 0.038]`
- `C_P1_Rew16 - C_S1_NoRestart (restart gain)`: `+0.0090` 95% CI `[-0.0036, 0.0217]`
- `C_P1_Rew16 - B_rewrite_resample`: `-0.0217` 95% CI `[-0.0362, -0.0072]`
- `C_P1_Adaptive - A_native`: `+0.0289` 95% CI `[0.0127, 0.0452]`
- `C_P1_Adaptive - B_rewrite_resample`: `-0.0181` 95% CI `[-0.0362, -0.0018]`
