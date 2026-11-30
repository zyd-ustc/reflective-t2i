# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`2400/2400`)

## t2i_compbench_pp (`n=2400`, triggered=`634` [26.4%], gated=`{'focused_add_recheck': 25, 'failed_json_parse': 33, 'focused_remove_recheck': 3, 'target_count_contradicts_prompt': 2, 'invalid_add_endpoints': 6, 'invalid_remove_endpoints': 2}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.6942** | 0.6942 | — | 0/477 (0.0%) | 0/157 (0.0%) | +0 | 0.03872 | 9.13s |
| `B_rewrite_resample` | **0.7417** | 0.7417 | — | 138/477 (28.9%) | 24/157 (15.3%) | +114 | 0.03810 | 24.75s |
| `C_reflective` | **0.7146** | 0.7146 | — | 75/477 (15.7%) | 26/157 (16.6%) | +49 | 0.03911 | 23.61s |
| `E_shuffled_feedback` | **0.7017** | 0.7017 | — | 43/477 (9.0%) | 25/157 (15.9%) | +18 | 0.03972 | 23.61s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0204 [0.0125, 0.0288]` | `C - B = -0.0271 [-0.0375, -0.0167]` | `C - E (causal) = +0.0129 [0.005, 0.0213]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 253 | 0.1739 | 0.4150 | **0.2648** | 0.2016 | 36/209 | 13/44 | +23 |
| `remove` | 88 | 0.5227 | 0.5682 | **0.4773** | 0.4886 | 3/42 | 7/46 | -4 |
| `attr` | 198 | 0.2980 | 0.4394 | **0.4293** | 0.3636 | 31/139 | 5/59 | +26 |
| `move` | 90 | 0.0889 | 0.3222 | **0.1333** | 0.1000 | 5/82 | 1/8 | +4 |

