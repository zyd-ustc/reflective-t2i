# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`2400/2400`)

## t2i_compbench_pp (`n=2400`, triggered=`485` [20.2%], gated=`{'failed_json_parse': 48, 'focused_add_recheck': 12, 'invalid_add_endpoints': 3, 'invalid_remove_endpoints': 1, 'current_count_already_matches_prompt': 1, 'removes_required_subject_to_zero': 1, 'focused_remove_recheck': 1}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.7683** | 0.7683 | — | 0/344 (0.0%) | 0/141 (0.0%) | +0 | 0.03235 | 11.01s |
| `B_rewrite_resample` | **0.7992** | 0.7992 | — | 101/344 (29.4%) | 27/141 (19.1%) | +74 | 0.03263 | 26.11s |
| `C_reflective` | **0.7925** | 0.7925 | — | 77/344 (22.4%) | 19/141 (13.5%) | +58 | 0.03330 | 25.25s |
| `E_shuffled_feedback` | **0.7775** | 0.7775 | — | 48/344 (14.0%) | 26/141 (18.4%) | +22 | 0.03371 | 25.25s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0242 [0.0158, 0.0325]` | `C - B = -0.0067 [-0.0167, 0.0033]` | `C - E (causal) = +0.0150 [0.0067, 0.0238]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 147 | 0.1973 | 0.4218 | **0.3810** | 0.2449 | 30/118 | 3/29 | +27 |
| `remove` | 68 | 0.4706 | 0.5294 | **0.5147** | 0.4706 | 10/36 | 7/32 | +3 |
| `attr` | 219 | 0.3242 | 0.4292 | **0.4292** | 0.3790 | 30/148 | 7/71 | +23 |
| `move` | 45 | 0.1778 | 0.4889 | **0.2667** | 0.2444 | 6/37 | 2/8 | +4 |

