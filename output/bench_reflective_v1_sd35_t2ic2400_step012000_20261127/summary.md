# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`2400/2400`)

## t2i_compbench_pp (`n=2400`, triggered=`777` [32.4%], gated=`{'focused_remove_recheck': 6, 'failed_json_parse': 47, 'focused_add_recheck': 33, 'removes_required_subject_to_zero': 1, 'invalid_add_endpoints': 14, 'invalid_remove_endpoints': 5, 'current_count_already_matches_prompt': 1, 'target_count_contradicts_prompt': 1}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.6142** | 0.6142 | — | 0/593 (0.0%) | 0/184 (0.0%) | +0 | 0.04551 | 8.46s |
| `B_rewrite_resample` | **0.6508** | 0.6508 | — | 123/593 (20.7%) | 35/184 (19.0%) | +88 | 0.04546 | 24.13s |
| `C_reflective` | **0.6383** | 0.6383 | — | 81/593 (13.7%) | 23/184 (12.5%) | +58 | 0.04563 | 23.28s |
| `E_shuffled_feedback` | **0.6254** | 0.6254 | — | 48/593 (8.1%) | 21/184 (11.4%) | +27 | 0.04655 | 23.28s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0242 [0.0163, 0.0325]` | `C - B = -0.0125 [-0.0238, -0.0013]` | `C - E (causal) = +0.0129 [0.005, 0.0208]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 310 | 0.1258 | 0.2710 | **0.2419** | 0.1742 | 43/271 | 7/39 | +36 |
| `remove` | 102 | 0.6078 | 0.6765 | **0.5980** | 0.6176 | 4/40 | 5/62 | -1 |
| `attr` | 241 | 0.2905 | 0.3361 | **0.3651** | 0.3195 | 27/171 | 9/70 | +18 |
| `move` | 116 | 0.1034 | 0.3190 | **0.1466** | 0.1379 | 7/104 | 2/12 | +5 |

