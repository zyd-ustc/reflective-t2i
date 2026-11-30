# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`800/800`)

## geneval2 (`n=800`, triggered=`558` [69.8%], gated=`{'focused_add_recheck': 33, 'focused_remove_recheck': 3, 'invalid_add_endpoints': 31, 'target_count_contradicts_prompt': 10, 'current_count_already_matches_prompt': 3, 'failed_json_parse': 8, 'removes_required_subject_to_zero': 1}`)
| Arm | Exact Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.1125** | 0.6688 | 0/553 (0.0%) | 0/5 (0.0%) | +0 | 0.05477 | 8.52s |
| `B_rewrite_resample` | **0.1325** | 0.6889 | 20/553 (3.6%) | 4/5 (80.0%) | +16 | 0.05515 | 23.68s |
| `C_reflective` | **0.1300** | 0.6854 | 16/553 (2.9%) | 2/5 (40.0%) | +14 | 0.05849 | 21.84s |
| `E_shuffled_feedback` | **0.1237** | 0.6725 | 11/553 (2.0%) | 2/5 (40.0%) | +9 | 0.06063 | 21.84s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0175 [0.0075, 0.0288]` | `C - B = -0.0025 [-0.0175, 0.0125]` | `C - E (causal) = +0.0063 [-0.0063, 0.0187]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 479 | 0.0063 | 0.0313 | **0.0271** | 0.0230 | 12/476 | 2/3 | +10 |
| `remove` | 27 | 0.0000 | 0.0000 | **0.0000** | 0.0370 | 0/27 | 0/0 | +0 |
| `attr` | 41 | 0.0488 | 0.0976 | **0.1463** | 0.0244 | 4/39 | 0/2 | +4 |
| `move` | 10 | 0.0000 | 0.1000 | **0.0000** | 0.1000 | 0/10 | 0/0 | +0 |

