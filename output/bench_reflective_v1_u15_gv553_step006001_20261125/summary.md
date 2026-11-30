# `reflective_t2i_v1` 64-NPU Closed-Loop Causal Benchmark Summary (`553/553`)

## geneval (`n=553`, triggered=`32` [5.8%], gated=`{'failed_json_parse': 5}`)
| Arm | Exact Acc ↑ | Macro Acc ↑ | Atomic QA ↑ | Fix / TrigFail ↑ | Damage / TrigPass ↓ | Net Fixed | Mean HF | Mean Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_native` | **0.9638** | 0.9629 | — | 0/13 (0.0%) | 0/19 (0.0%) | +0 | 0.03212 | 11.18s |
| `B_rewrite_resample` | **0.9675** | 0.9671 | — | 6/13 (46.2%) | 4/19 (21.1%) | +2 | 0.03213 | 23.31s |
| `C_reflective` | **0.9729** | 0.9720 | — | 7/13 (53.8%) | 2/19 (10.5%) | +5 | 0.03220 | 23.07s |
| `E_shuffled_feedback` | **0.9638** | 0.9629 | — | 0/13 (0.0%) | 0/19 (0.0%) | +0 | 0.03244 | 23.07s |
- Paired Δ Exact Acc (95% CI): `C - A = +0.0090 [-0.0018, 0.0199]` | `C - B = +0.0054 [-0.0054, 0.0163]` | `C - E (causal) = +0.0090 [-0.0018, 0.0199]`

| Action (triggered) | n | A_native Acc | B_rewrite Acc | C_reflective Acc | E_shuffled Acc | C Fix / TF | C Dmg / TP | C Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `add` | 4 | 0.0000 | 0.5000 | **0.7500** | 0.0000 | 3/4 | 0/0 | +3 |
| `remove` | 14 | 0.7143 | 0.8571 | **0.8571** | 0.7143 | 2/4 | 0/10 | +2 |
| `attr` | 11 | 0.5455 | 0.5455 | **0.5455** | 0.5455 | 2/5 | 2/6 | +0 |
| `move` | 3 | 1.0000 | 0.3333 | **1.0000** | 1.0000 | 0/0 | 0/3 | +0 |

